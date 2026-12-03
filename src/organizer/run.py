"""The `organize` task: refresh a workspace's suggestions about its imports.

Queued by `POST /ingest/suggestions/refresh` and run by the deriver, so a large
import never ties up a request. It reads the import in a read-only window, runs
the identity rules with no session held, then does the model work its level
asks for (`ORGANIZER_LEVEL`, or the workspace's `organizer.level`):

- `off`: none.
- `low` and `medium`: one pass of the roster stage (`roster.py`), a model
  reading every account and grouping one person's, with `LOW_MODEL_CONFIG` or
  `MODEL_CONFIG`.
- `high`: two roster passes with `MODEL_CONFIG`. A pair both make is `same`;
  a pair only one makes, and a pair the rules leave at `low` that neither
  makes, goes to the per-pair judge (`judge.py`), after the decision model
  when one is configured.

It then runs the bot rules over a sample of each account's latest messages and
writes the suggestions in one short transaction (`crud.ingest_suggestions`).
Last, during the dry run, it applies every open `high` `same_person`
suggestion, each in a transaction of its own, unless the workspace sets
`organizer.apply` to false (`apply_confident`). A workspace that is gone or
isn't an auto workspace has nothing to organize. Experimental.
"""

import asyncio
import datetime
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, cast

from sqlalchemy import select
from sqlalchemy.exc import DBAPIError

from src import models
from src.cache.client import safe_cache_delete
from src.config import (
    ConfiguredModelSettings,
    OrganizerLevel,
    resolve_model_config,
    settings,
)
from src.crud.ingest_status import session_summaries, sessions_query
from src.crud.ingest_suggestions import (
    accept_suggestion,
    decided_bots,
    dismissed_pairs,
    excluded_peers,
    finding_rows,
    load_inputs,
    open_high_pairs,
    open_model_pairs,
    sample_posts,
    save_suggestions,
)
from src.crud.peer import peer_cache_key
from src.crud.session import session_cache_key
from src.dependencies import tracked_db
from src.exceptions import HonchoException
from src.llm.credentials import default_transport_api_key, resolve_credentials
from src.organizer import bots, decision, roster
from src.organizer.identity import (
    Account,
    Candidate,
    Comparison,
    Judgment,
    Post,
    compare,
    suggest_from,
    to_judge,
)
from src.organizer.judge import judge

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


_LEVELS: tuple[OrganizerLevel, ...] = ("off", "low", "medium", "high")


def organizer_level(configuration: dict[str, Any] | None) -> OrganizerLevel:
    """The workspace's `organizer.level` if set, else the server's `ORGANIZER_LEVEL`."""
    organizer = (configuration or {}).get("organizer")
    value: object = (
        cast(dict[str, object], organizer).get("level")
        if isinstance(organizer, dict)
        else None
    )
    for level in _LEVELS:
        if value == level:
            return level
    return settings.ORGANIZER.LEVEL


def organizer_applies(configuration: dict[str, Any] | None) -> bool:
    """Whether the organizer applies its confident links: the workspace's
    `organizer.apply`, true unless set to false."""
    organizer = (configuration or {}).get("organizer")
    if not isinstance(organizer, dict):
        return True
    return cast(dict[str, object], organizer).get("apply") is not False


async def apply_confident(workspace_name: str) -> int:
    """Apply the workspace's open `high` `same_person` suggestions; how many applied.

    Strongest first, each in a transaction of its own, so one the link refuses
    (or that an earlier one made moot) stays open for a person and the rest
    still apply. Does nothing outside the dry run: `accept_suggestion` refuses
    the organizer there.
    """
    table = models.IngestSuggestion
    async with tracked_db("organize_apply_read", read_only=True) as db:
        ids = list(
            await db.scalars(
                select(table.id)
                .where(
                    table.tenant_id == models.scoped_tenant_id(),
                    table.workspace_name == workspace_name,
                    table.kind == "same_person",
                    table.status == "open",
                    table.confidence == "high",
                )
                .order_by(table.score.desc(), table.id)
            )
        )
    applied = 0
    for suggestion_id in ids:
        try:
            async with tracked_db("organize_apply") as db:
                _, result = await accept_suggestion(
                    db, workspace_name, suggestion_id, None, actor="organizer"
                )
                await db.commit()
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


SampleLoader = Callable[[set[str]], Awaitable[dict[str, list[Post]]]]
"""Each account's latest messages in full, for the accounts given (`sample_posts`)."""


@dataclass(frozen=True)
class ModelWork:
    """What a refresh's model work made of the workspace's pairs."""

    judgments: dict[tuple[str, str], Judgment]
    tokens: int
    """Every model call's tokens, including passes that grouped nothing."""
    passes: tuple[roster.Proposal, ...] = ()

    def reconsidered(self, pair: tuple[str, str]) -> bool:
        """Whether every roster pass read both accounts in one call."""
        return bool(self.passes) and all(p.read_together(pair) for p in self.passes)


async def model_judgments(
    workspace_name: str,
    level: OrganizerLevel,
    comparison: Comparison,
    accounts: list[Account],
    posts: list[Post],
    dismissed: set[tuple[str, str]],
    load_samples: SampleLoader,
) -> ModelWork | None:
    """What the level's model work makes of the workspace's pairs; None when
    none ran (the level is off, there is nothing to read, no key, a failed or
    cut-off call), so the suggestions a model made earlier stay as they were.

    A pair the rules make `high` is theirs: the judge never reads it.
    `load_samples` is called only at `high`, for the accounts the judge reads.
    """
    if level == "off" or not posts:
        # Right after a reset there is nothing to read.
        return None
    model_config = (
        settings.ORGANIZER.LOW_MODEL_CONFIG
        if level == "low"
        else settings.ORGANIZER.MODEL_CONFIG
    )
    if not model_reachable(model_config):
        logger.info(
            "Organizer model work skipped for %s: no API key for its transport",
            workspace_name,
        )
        return None
    passes = 2 if level == "high" else 1
    # One limit for the whole refresh, however many passes and batches.
    limit = asyncio.Semaphore(settings.ORGANIZER.CONCURRENCY)
    proposals = await asyncio.gather(
        *(
            roster.propose(workspace_name, accounts, posts, model_config, limit)
            for _ in range(passes)
        )
    )
    done = [p for p in proposals if p is not None]
    if len(done) < passes:
        return None
    judgments = roster.judgments(done)
    tokens = sum(p.tokens for p in done)
    if level != "high":
        return ModelWork(judgments, tokens, tuple(done))
    # What the passes disagree on, and what the rules leave for a person that
    # neither pass grouped, goes to the per-pair judge.
    authors = {p.author for p in posts}
    unsure = {pair for pair, j in judgments.items() if j.verdict == "unsure"}
    candidates = {c.accounts: c for c in comparison.candidates}
    people = comparison.people

    def judgeable(pair: tuple[str, str]) -> bool:
        """Not the rules' `high`, not dismissed, not one peer already."""
        if (c := candidates.get(pair)) is not None and c.rules == "high":
            return False
        a, b = people.get(pair[0]), people.get(pair[1])
        return (
            pair not in comparison.dismissed
            and a is not None
            and b is not None
            and (a.peer is None or a.peer != b.peer)
        )

    unsure = {pair for pair in unsure if judgeable(pair)}
    pairs = [
        candidates.get(pair)
        or Candidate(
            accounts=pair,
            evidence=(),
            rules=None,
            score=0.0,
            same_instance=False,
            talk=pair in comparison.talks,
        )
        for pair in sorted(unsure)
    ] + [c for c in to_judge(comparison) if c.accounts not in judgments]
    pairs = [c for c in pairs if all(k in authors for k in c.accounts)]
    if not pairs:
        return ModelWork(judgments, tokens, tuple(done))
    samples = await load_samples({k for c in pairs for k in c.accounts})
    # A decision model, when configured, settles the pairs it's confident
    # about; the LLM judges the rest.
    asked: dict[tuple[str, str], decision.Probability] = {}
    settled: dict[tuple[str, str], Judgment] = {}
    if decision.configured():
        asked = await decision.ask(pairs, accounts, posts, samples, dismissed=dismissed)
        settled = decision.settled(asked)
    rest = [c for c in pairs if c.accounts not in settled]
    judged = (
        await judge(workspace_name, rest, accounts, posts, samples, dismissed=dismissed)
        if rest
        else {}
    )
    tokens += sum(p.tokens for p in asked.values())
    tokens += sum(j.tokens for j in judged.values())
    for pair, j in {**settled, **judged}.items():
        # A pair costs every call made about it.
        spent = j.tokens + (
            asked[pair].tokens if pair in asked and pair in judged else 0
        )
        if pair in judgments:
            spent += judgments[pair].tokens
        judgments[pair] = replace(j, tokens=spent)
    return ModelWork(judgments, tokens, tuple(done))


async def refresh_suggestions(workspace_name: str) -> None:
    """Run the identity rules over the workspace's imports and store what they suggest."""
    started = datetime.datetime.now(datetime.UTC)
    async with tracked_db("organize_read", read_only=True) as db:
        workspace = (
            await db.execute(
                select(models.Workspace.id, models.Workspace.configuration).where(
                    models.Workspace.tenant_id == models.scoped_tenant_id(),
                    models.Workspace.name == workspace_name,
                    models.Workspace.auto_enabled_at.is_not(None),
                )
            )
        ).one_or_none()
        if workspace is None:
            logger.info("Not organizing %s: no such auto workspace", workspace_name)
            return
        workspace_id, configuration = workspace.tuple()
        inputs = await load_inputs(db, workspace_name)
        retained = await open_high_pairs(db, workspace_name)
        made_by_model = await open_model_pairs(db, workspace_name)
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
                and a.kind in ("external", "provisional")
                and a.key in written_by
            },
            bots.SAMPLE_MESSAGES,
        )

    clock = time.monotonic()
    comparison = compare(inputs.accounts, inputs.posts, dismissed)
    level = organizer_level(configuration)

    async def load_samples(keys: set[str]) -> dict[str, list[Post]]:
        async with tracked_db("organize_samples", read_only=True) as db:
            return await sample_posts(
                db, workspace_name, keys, settings.ORGANIZER.SAMPLE_MESSAGES
            )

    ran = await model_judgments(
        workspace_name,
        level,
        comparison,
        inputs.accounts,
        inputs.posts,
        set(dismissed),
        load_samples,
    )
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
    # Checked with the `high` suggestions still open from earlier refreshes:
    # accepting them all must not join two people either.
    found, demoted = suggest_from(comparison, retained, judgments)
    # A pair a model found to be two people is withdrawn, unless the rules
    # still suggest it (their `high` is theirs to keep).
    made = {s.accounts for s in found}
    withdrawn = [
        *(
            pair
            for pair, j in judgments.items()
            if j.verdict == "different" and pair not in made
        ),
        *sorted(stale),
    ]

    found_bots = bots.find_bots(inputs.accounts, inputs.posts, bot_samples, excluded)
    bot_authors = (
        {a.key for a in inputs.accounts if a.bot}
        | accepted
        | {f.subject for f in found_bots if f.confidence == "high"}
    ) - not_bots
    noisy = bots.noisy_sessions(
        {s.session_id: s.modeled for s in sessions}, inputs.posts, bot_authors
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
        )
        await db.commit()
    applied = (
        await apply_confident(workspace_name) if organizer_applies(configuration) else 0
    )
    logger.info(
        "Organized %s: %d accounts, %d records, %d suggestions (%d written,"
        + " %d applied), %d bots, %d noisy sessions,"
        + " %d judged by a model (level %s) for %d tokens, in %.1fs",
        workspace_name,
        len(inputs.accounts),
        len(inputs.posts),
        len(found),
        written,
        applied,
        len(found_bots),
        len(noisy),
        len(judgments),
        level,
        ran.tokens if ran is not None else 0,
        elapsed,
    )
