"""The `organize` task: refresh a workspace's suggestions about its imports.

Queued by `POST /ingest/suggestions/refresh` and run by the deriver, so a large
import never ties up a request. It reads the import in a read-only window, runs
the identity rules with no session held, has a model judge the pairs they leave
at `low` (the model stage, unless the workspace or the server turns it off),
runs the bot rules over a sample of each account's latest messages, then writes
the suggestions in one short transaction (`crud.ingest_suggestions`). A
workspace that is gone or isn't an auto workspace has nothing to organize.
Experimental.
"""

import datetime
import logging
import time
from dataclasses import replace
from typing import Any, cast

from sqlalchemy import select

from src import models
from src.config import resolve_model_config, settings
from src.crud.ingest_status import session_summaries, sessions_query
from src.crud.ingest_suggestions import (
    decided_bots,
    dismissed_pairs,
    excluded_peers,
    finding_rows,
    load_inputs,
    open_high_pairs,
    sample_posts,
    save_suggestions,
)
from src.dependencies import tracked_db
from src.llm.credentials import default_transport_api_key, resolve_credentials
from src.organizer import bots, decision
from src.organizer.identity import Judgment, compare, suggest_from, to_judge
from src.organizer.judge import judge

logger = logging.getLogger(__name__)


def model_reachable() -> bool:
    """Whether the organizer's model, or its fallback, can be called: its
    transport has an API key, or its config names a base URL (a proxy or a
    local server)."""
    config = resolve_model_config(settings.ORGANIZER.MODEL_CONFIG)
    credentials = resolve_credentials(config)
    if credentials["api_key"] or credentials["api_base"]:
        return True
    fallback = config.fallback
    return fallback is not None and bool(
        fallback.api_key
        or fallback.base_url
        or default_transport_api_key(fallback.transport)
    )


def model_stage_on(configuration: dict[str, Any] | None) -> bool:
    """Whether the model stage runs: the workspace's `organizer.model_stage` if
    set, else the server's `ORGANIZER_MODEL_STAGE`."""
    organizer = (configuration or {}).get("organizer")
    value: object = (
        cast(dict[str, object], organizer).get("model_stage")
        if isinstance(organizer, dict)
        else None
    )
    return settings.ORGANIZER.MODEL_STAGE if value is None else bool(value)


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
    # A pair is judged only while both accounts have records of their own: after
    # a reset there is nothing to read, and their suggestion stays as it was.
    authors = {p.author for p in inputs.posts}
    stage_on = model_stage_on(configuration)
    llm_on = stage_on and model_reachable()
    if stage_on and not llm_on and not decision.configured():
        logger.info(
            "Model stage skipped for %s: no API key for the organizer's transport",
            workspace_name,
        )
    pairs = [
        c
        for c in to_judge(comparison)
        if (llm_on or (stage_on and decision.configured()))
        and all(k in authors for k in c.accounts)
    ]
    judgments: dict[tuple[str, str], Judgment] = {}
    if pairs:
        async with tracked_db("organize_samples", read_only=True) as db:
            samples = await sample_posts(
                db,
                workspace_name,
                {k for c in pairs for k in c.accounts},
                settings.ORGANIZER.SAMPLE_MESSAGES,
            )
        # A decision model, when configured, settles the pairs it's confident
        # about; the LLM judges the rest.
        asked: dict[tuple[str, str], decision.Probability] = {}
        if decision.configured():
            asked = await decision.ask(
                pairs, inputs.accounts, inputs.posts, samples, dismissed=dismissed
            )
            judgments = decision.settled(asked)
        rest = [c for c in pairs if c.accounts not in judgments]
        if rest and llm_on:
            judged = await judge(
                workspace_name,
                rest,
                inputs.accounts,
                inputs.posts,
                samples,
                dismissed=dismissed,
            )
            # A pair the decision model passed on cost both calls.
            judgments |= {
                pair: replace(
                    j, tokens=j.tokens + (asked[pair].tokens if pair in asked else 0)
                )
                for pair, j in judged.items()
            }
    # Checked with the `high` suggestions still open from earlier refreshes:
    # accepting them all must not join two people either.
    found, demoted = suggest_from(comparison, retained, judgments)
    withdrawn = [pair for pair, j in judgments.items() if j.verdict == "different"]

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
        )
        await db.commit()
    logger.info(
        "Organized %s: %d accounts, %d records, %d suggestions (%d written),"
        + " %d bots, %d noisy sessions,"
        + " %d judged by a model for %d tokens, in %.1fs",
        workspace_name,
        len(inputs.accounts),
        len(inputs.posts),
        len(found),
        written,
        len(found_bots),
        len(noisy),
        len(judgments),
        sum(j.tokens for j in judgments.values()),
        elapsed,
    )
