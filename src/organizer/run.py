"""The `organize` task: refresh a workspace's suggestions about its imports.

Queued by `POST /ingest/suggestions/refresh`, or on its own once ingest has
changed the workspace's records (`crud.ingest_refresh`), and run by the deriver,
so a large import never ties up a request. It reads the import in a read-only
window and runs the identity rules with no session held. Unless the model is
off (`ORGANIZER_MODEL_ENABLED`, or the workspace's `organizer.model_enabled`),
one roster call (`roster.py`) then reads every account and groups the ones that
are one person.

It then runs the bot rules over a sample of each account's latest messages and
writes the suggestions in one short transaction (`crud.ingest_suggestions`).
Last, during the dry run, it takes back each link it applied whose two
accounts now talk to each other (`drop_contradicted`), then applies every open
`high` `same_peer` suggestion, each in a transaction of its own, unless the
workspace sets `organizer.apply` to false (`apply_confident`). It applies only
links whose people's every source is still in its dry run: after a source's dry
run, every link into its accounts is a person's to make. Then, after the dry
run, it releases each held person no suggestion names once its hold window has
passed, and records when the next window ends (`settle_held`); one a
suggestion names waits for a person. A workspace
that is gone or isn't an auto workspace has nothing to organize. Experimental.
"""

import asyncio
import datetime
import logging
import time
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import DateTime, func, not_, select
from sqlalchemy.exc import DBAPIError

from src import models
from src.cache.client import safe_cache_delete
from src.config import ConfiguredModelSettings, resolve_model_config, settings
from src.crud.ingest_dry_run import read_dry_run
from src.crud.ingest_hold import (
    HoldOutcome,
    after_release,
    held_accounts,
    hold_window,
    release_people,
)
from src.crud.ingest_refresh import set_hold_due
from src.crud.ingest_status import session_summaries, sessions_query
from src.crud.ingest_suggestions import (
    accept_suggestion,
    already_linked,
    applied_pairs,
    current_peers,
    decided_bots,
    dismissed_pairs,
    drop_suggestion,
    excluded_peers,
    finding_rows,
    load_inputs,
    open_high_pairs,
    open_model_pairs,
    open_pairs,
    sample_posts,
    save_suggestions,
    unlinkable_held,
)
from src.crud.peer import peer_cache_key
from src.crud.session import session_cache_key
from src.dependencies import tracked_db
from src.exceptions import HonchoException
from src.llm.credentials import default_transport_api_key, resolve_credentials
from src.organizer import bots, roster
from src.organizer.identity import Account, Judgment, Post, compare, suggest_from

logger = logging.getLogger(__name__)


def model_reachable(model_config: ConfiguredModelSettings) -> bool:
    """Whether a model, or its fallback, can be called: its transport has an
    API key, or its config names a base URL (a proxy or a local server)."""
    config = resolve_model_config(model_config)
    credentials = resolve_credentials(config)
    if credentials["api_key"] or credentials["api_base"]:
        return True
    fallback = config.fallback
    return fallback is not None and bool(
        fallback.api_key
        or fallback.base_url
        or default_transport_api_key(fallback.transport)
    )


def organizer_model_enabled(configuration: dict[str, Any] | None) -> bool:
    """The workspace's `organizer.model_enabled` if set, else the server's
    `ORGANIZER_MODEL_ENABLED`."""
    organizer = (configuration or {}).get("organizer")
    value: object = (
        cast(dict[str, object], organizer).get("model_enabled")
        if isinstance(organizer, dict)
        else None
    )
    return value if isinstance(value, bool) else settings.ORGANIZER.MODEL_ENABLED


def organizer_applies(configuration: dict[str, Any] | None) -> bool:
    """Whether the organizer applies its confident links: the workspace's
    `organizer.apply`, true unless set to false."""
    organizer = (configuration or {}).get("organizer")
    if not isinstance(organizer, dict):
        return True
    return cast(dict[str, object], organizer).get("apply") is not False


async def apply_confident(workspace_name: str) -> int:
    """Apply the workspace's open `high` `same_peer` suggestions; how many applied.

    Strongest first, each in a transaction of its own, so one the link refuses
    (or that an earlier one made moot) stays open for a person and the rest
    still apply. `accept_suggestion` refuses the organizer every link whose
    people's sources aren't all still in their dry run, so those stay open for
    a person.
    """
    table = models.IngestSuggestion
    async with tracked_db("organize_apply_read", read_only=True) as db:
        ids = list(
            await db.scalars(
                select(table.id)
                .where(
                    table.tenant_id == models.scoped_tenant_id(),
                    table.workspace_name == workspace_name,
                    table.kind == "same_peer",
                    table.status == "open",
                    table.confidence == "high",
                )
                .order_by(table.score.desc(), table.id)
            )
        )
    applied = 0
    for suggestion_id in ids:
        released: list[HoldOutcome] = []
        try:
            async with tracked_db("organize_apply") as db:
                _, result = await accept_suggestion(
                    db,
                    workspace_name,
                    suggestion_id,
                    None,
                    actor="organizer",
                    released=released,
                )
                await db.commit()
                await after_release(db, workspace_name, released)
        except (HonchoException, DBAPIError) as e:
            logger.info(
                "Left suggestion %s of %s for a person: %s",
                suggestion_id,
                workspace_name,
                e,
            )
            continue
        applied += 1
        if result is not None:
            for name in (result.peer_id, *result.merged):
                await safe_cache_delete(peer_cache_key(workspace_name, name))
            for name in result.sessions:
                await safe_cache_delete(session_cache_key(workspace_name, name))
    return applied


async def settle_held(
    workspace_name: str,
    configuration: dict[str, Any] | None,
    *,
    assessed: bool,
    accounts: set[str],
) -> int:
    """Release the held people no suggestion names, once their window has passed.

    A person held for review whose accounts no open `same_peer` suggestion
    names (one nobody can apply to it names no one, nor one whose accounts are
    already one peer), and who has waited the
    workspace's hold window, matches no one: it's released as a new person, each
    in a transaction of its own,
    and logged as the organizer's. Only when this refresh's `assessed` the
    workspace in full (the model is off or unreachable, or its call ran): after
    a failed call nobody is released, and a refresh is due again after the
    quiet period. Only accounts in `accounts` (the ones this refresh read) can
    be released: one held since was never assessed, and waits for the next
    refresh. Records when the next window ends, so a refresh comes due then.
    Returns how many people were released.
    """
    window = hold_window(configuration)
    suggestion = models.IngestSuggestion
    async with tracked_db("organize_held_read", read_only=True) as db:
        # The database's clock wrote every `held_at`, so it judges the windows,
        # in UTC as `hold_ends` keeps them.
        now = (
            (
                await db.execute(
                    select(func.statement_timestamp(type_=DateTime(timezone=True)))
                )
            )
            .scalar_one()
            .astimezone(datetime.UTC)
        )
        held = await held_accounts(db, workspace_name)
        # An applied suggestion names nobody: its link released what it could,
        # and two people it left held (both new) still wait out their window.
        # Neither does an open one no one can apply to a held person, nor one
        # whose accounts are already one peer: it has nothing left to decide.
        open_rows = (
            await db.scalars(
                select(suggestion).where(
                    suggestion.tenant_id == models.scoped_tenant_id(),
                    suggestion.workspace_name == workspace_name,
                    suggestion.kind == "same_peer",
                    suggestion.status == "open",
                    not_(already_linked()),
                )
            )
        ).all()
        stuck = await unlinkable_held(db, workspace_name, open_rows)
        named = {
            str(account.get("subject"))
            for row in open_rows
            if row.id not in stuck
            for account in row.accounts
        }
    people: dict[str, list[tuple[bool, datetime.datetime]]] = {}
    unread: set[str] = set()
    for binding_id, peer_name, held_at in held:
        people.setdefault(peer_name, []).append(
            (binding_id in named, hold_ends(held_at, window))
        )
        if binding_id not in accounts:
            unread.add(peer_name)
    waiting = {
        name: max(due for _, due in entries)
        for name, entries in people.items()
        if not any(is_named for is_named, _ in entries)
    }
    released = 0
    for name in sorted(
        n for n, due in waiting.items() if due <= now and assessed and n not in unread
    ):
        try:
            async with tracked_db("organize_release") as db:
                outcome = await release_people(
                    db, workspace_name, [name], actor="organizer"
                )
                await db.commit()
                await after_release(db, workspace_name, [outcome])
        except (HonchoException, DBAPIError) as e:
            logger.info("Left held person %s of %s: %s", name, workspace_name, e)
            continue
        released += 1
        del waiting[name]
    later = [due for due in waiting.values() if due > now]
    if any(due <= now for due in waiting.values()):
        # Past its window, but this refresh couldn't tell: try again soon.
        later.append(
            now + datetime.timedelta(seconds=settings.ORGANIZER.REFRESH_QUIET_SECONDS)
        )
    async with tracked_db("organize_hold_due") as db:
        await set_hold_due(db, workspace_name, min(later) if later else None)
        await db.commit()
    return released


def hold_ends(
    held_at: datetime.datetime, window: datetime.timedelta
) -> datetime.datetime:
    """When a hold that began at `held_at` ends, in UTC.

    The database hands back times in its own zone, which may change its clocks;
    two times in one zone compare by wall clock, so deadlines are kept in UTC.
    """
    return held_at.astimezone(datetime.UTC) + window


TALK = "the two accounts talk to each other"


def contradicted(
    applied: dict[tuple[str, str], str], talks: set[tuple[str, str]]
) -> dict[str, str]:
    """The applied links evidence now says are two people, each suggestion's ID
    with why: the two accounts it joined address or reply to each other, which
    one person's accounts don't. Only the link's own pair counts, so a link is
    never dropped for what another link brought."""
    return {
        suggestion_id: TALK
        for pair, suggestion_id in sorted(applied.items())
        if pair in talks
    }


async def drop_contradicted(workspace_name: str, dropping: dict[str, str]) -> int:
    """Take back the links `contradicted` names; how many were taken back.

    Each in a transaction of its own, so one that can't go back (a person
    confirmed it meanwhile, the dry run ended, or a later link stands on it)
    is left as it is and the rest still drop. One a later link stood on may
    go back once that link has, so the refused ones are tried again while a
    round drops any.
    """
    dropped = 0
    waiting = dict(dropping)
    refused: dict[str, Exception] = {}
    while waiting:
        refused = {}
        for suggestion_id, reason in waiting.items():
            try:
                async with tracked_db("organize_drop") as db:
                    row, unlinked = await drop_suggestion(
                        db, workspace_name, suggestion_id, reason
                    )
                    peers = await current_peers(
                        db, workspace_name, [a["subject"] for a in row.accounts]
                    )
                    await db.commit()
            except (HonchoException, DBAPIError) as e:
                refused[suggestion_id] = e
                continue
            dropped += 1
            for name in {*peers.values(), *(u.peer_id for u in unlinked)}:
                await safe_cache_delete(peer_cache_key(workspace_name, name))
            for name in {n for u in unlinked for n in u.sessions}:
                await safe_cache_delete(session_cache_key(workspace_name, name))
        if len(refused) == len(waiting):
            break
        waiting = {s: waiting[s] for s in refused}
    for suggestion_id, e in refused.items():
        logger.info(
            "Left applied suggestion %s of %s in place: %s",
            suggestion_id,
            workspace_name,
            e,
        )
    return dropped


@dataclass(frozen=True)
class ModelWork:
    """What a refresh's roster call made of the workspace's accounts."""

    judgments: dict[tuple[str, str], Judgment]
    tokens: int
    """The call's tokens, even when it grouped nothing."""
    proposal: roster.Proposal

    def reconsidered(self, pair: tuple[str, str]) -> bool:
        """Whether the call read both accounts together."""
        return self.proposal.read_together(pair)


async def model_judgments(
    workspace_name: str,
    enabled: bool,
    accounts: list[Account],
    posts: list[Post],
) -> ModelWork | None:
    """The pairs the roster call groups; None when it didn't run (the model is
    off, there is nothing to read, no key, a failed or cut-off call), so the
    suggestions a model made earlier stay as they were."""
    if not enabled or not posts:
        # Right after a reset there is nothing to read.
        return None
    model_config = settings.ORGANIZER.MODEL_CONFIG
    if not model_reachable(model_config):
        logger.info(
            "Organizer model work skipped for %s: no API key for its transport",
            workspace_name,
        )
        return None
    limit = asyncio.Semaphore(settings.ORGANIZER.CONCURRENCY)
    proposal = await roster.propose(
        workspace_name, accounts, posts, model_config, limit
    )
    if proposal is None:
        return None
    return ModelWork(roster.judgments(proposal), proposal.tokens, proposal)


async def refresh_suggestions(workspace_name: str) -> None:
    """Run the identity rules over the workspace's imports and store what they suggest."""
    started = datetime.datetime.now(datetime.UTC)
    async with tracked_db("organize_read", read_only=True) as db:
        workspace = (
            await db.execute(
                select(
                    models.Workspace.id,
                    models.Workspace.configuration,
                    models.Workspace.ingest_derived_at,
                ).where(
                    models.Workspace.tenant_id == models.scoped_tenant_id(),
                    models.Workspace.name == workspace_name,
                    models.Workspace.auto_enabled_at.is_not(None),
                )
            )
        ).one_or_none()
        if workspace is None:
            logger.info("Not organizing %s: no such auto workspace", workspace_name)
            return
        workspace_id, configuration, derived_at = workspace.tuple()
        # Accounts are held only after a source's dry run.
        dry_run = await read_dry_run(db, workspace_name)
        holds_possible = dry_run is not None and not dry_run.untouched
        inputs = await load_inputs(db, workspace_name)
        retained = await open_high_pairs(db, workspace_name)
        # Taken back only in the dry run; after it they wait for steering.
        applied = await applied_pairs(db, workspace_name) if derived_at is None else {}
        made_by_model = await open_model_pairs(db, workspace_name)
        open_now = await open_pairs(db, workspace_name)
        dismissed = await dismissed_pairs(db, workspace_name)
        excluded = await excluded_peers(db, workspace_name)
        accepted, not_bots = await decided_bots(db, workspace_name)
        sessions = session_summaries(
            (await db.execute(sessions_query(workspace_name))).all(),
            models.Workspace(configuration=configuration or {}),
        )
        # Every author's, not only those with enough messages to judge: an
        # opening many authors share is the source's framing.
        written_by = {p.author for p in inputs.posts}
        bot_samples = await sample_posts(
            db,
            workspace_name,
            {
                a.key
                for a in inputs.accounts
                if not a.bot
                and a.linkable
                and a.kind in ("external", "provisional")
                and a.key in written_by
            },
            bots.SAMPLE_MESSAGES,
        )

    clock = time.monotonic()
    # The rules are plain Python over every account and record: they run in a
    # thread, so a large workspace never stalls the deriver's event loop.
    comparison = await asyncio.to_thread(
        compare, inputs.accounts, inputs.posts, dismissed
    )
    enabled = organizer_model_enabled(configuration)
    ran = await model_judgments(workspace_name, enabled, inputs.accounts, inputs.posts)
    judgments = ran.judgments if ran is not None else {}
    # A suggestion a model made earlier that this refresh's model work didn't
    # make again, and the rules don't make, has nothing behind it now: when
    # both its accounts are still in records, as writer or participant.
    # Otherwise (after a reset, or a session deleted) it stays as it was.
    stale: set[tuple[str, str]] = set()
    present = {p.author for p in inputs.posts} | {
        k for p in inputs.posts for k in p.participants
    }
    if ran is not None:
        rules_made = {c.accounts for c in comparison.candidates if c.rules is not None}
        stale = {
            pair
            for pair in set(made_by_model) - judgments.keys() - rules_made
            if all(k in present for k in pair) and ran.reconsidered(pair)
        }
        retained = [pair for pair in retained if pair not in stale]
    # An account marked unlinkable is never linked: an open suggestion made
    # before a record said so is withdrawn, so no one can accept or apply it.
    unlinkable = {a.key for a in inputs.accounts if not a.linkable}
    if unlinkable:
        stale |= {pair for pair in open_now if unlinkable.intersection(pair)}
        retained = [pair for pair in retained if not unlinkable.intersection(pair)]
    # Checked with the `high` suggestions still open from earlier refreshes:
    # accepting them all must not join two people either.
    found, demoted = await asyncio.to_thread(
        suggest_from, comparison, retained, judgments
    )
    withdrawn = sorted(stale)

    found_bots = await asyncio.to_thread(
        bots.find_bots, inputs.accounts, inputs.posts, bot_samples, excluded
    )
    bot_authors = (
        {a.key for a in inputs.accounts if a.bot}
        | accepted
        | {f.subject for f in found_bots if f.confidence == "high"}
    ) - not_bots
    noisy = await asyncio.to_thread(
        bots.noisy_sessions,
        {s.session_id: s.modeled for s in sessions},
        inputs.posts,
        bot_authors,
    )
    session_snapshots = {
        s.session_id: {
            "subject": s.session_id,
            "kind": "session",
            "source": s.source,
            "source_instance": s.source_instance,
            "id": None,
            "display_name": s.display_name,
            "handle": None,
            "records": s.messages,
        }
        for s in sessions
    }
    others = [
        *finding_rows(workspace_name, "bot", found_bots, inputs.snapshots, started),
        *finding_rows(
            workspace_name, "noisy_session", noisy, session_snapshots, started
        ),
    ]
    elapsed = time.monotonic() - clock

    async with tracked_db("organize_write") as db:
        written = await save_suggestions(
            db,
            workspace_name,
            workspace_id,
            found,
            inputs.snapshots,
            started,
            demoted,
            withdrawn,
            others,
            present,
            bots.people_in_other_sources(inputs.accounts)
            - {f.subject for f in found_bots},
        )
        await db.commit()
    # Drops first: a link taken back is `low` now, so it isn't applied again.
    dropped = await drop_contradicted(
        workspace_name, contradicted(applied, comparison.talks)
    )
    applied_now = (
        await apply_confident(workspace_name) if organizer_applies(configuration) else 0
    )
    released_new = 0
    if holds_possible:
        released_new = await settle_held(
            workspace_name,
            configuration,
            assessed=not enabled
            or not model_reachable(settings.ORGANIZER.MODEL_CONFIG)
            or ran is not None,
            accounts={a.key for a in inputs.accounts},
        )
    logger.info(
        "Organized %s: %d accounts, %d records, %d suggestions (%d written,"
        + " %d applied, %d dropped), %d held people released, %d bots,"
        + " %d noisy sessions,"
        + " %d grouped by the model (%s) for %d tokens, in %.1fs",
        workspace_name,
        len(inputs.accounts),
        len(inputs.posts),
        len(found),
        written,
        applied_now,
        dropped,
        released_new,
        len(found_bots),
        len(noisy),
        len(judgments),
        "on" if enabled else "off",
        ran.tokens if ran is not None else 0,
        elapsed,
    )
