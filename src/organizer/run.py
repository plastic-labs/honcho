"""The `organize` task: refresh a workspace's suggestions about its imports.

Queued by `POST /ingest/suggestions/refresh` and run by the deriver, so a large
import never ties up a request. It reads the import in a read-only window, runs
the rules with no session held, has a model judge the pairs the rules leave at
`low` (the model stage, unless the workspace or the server turns it off), then
writes the suggestions in one short transaction (`crud.ingest_suggestions`). A
workspace that is gone or isn't an auto workspace has nothing to organize.
Experimental.
"""

import datetime
import logging
import time
from typing import Any, cast

from sqlalchemy import select

from src import models
from src.config import settings
from src.crud.ingest_suggestions import (
    dismissed_pairs,
    load_inputs,
    open_high_pairs,
    sample_posts,
    save_suggestions,
)
from src.dependencies import tracked_db
from src.organizer.identity import Judgment, compare, suggest_from, to_judge
from src.organizer.judge import judge

logger = logging.getLogger(__name__)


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

    clock = time.monotonic()
    comparison = compare(inputs.accounts, inputs.posts, dismissed)
    # A pair is judged only while both accounts have records of their own: after
    # a reset there is nothing to read, and their suggestion stays as it was.
    authors = {p.author for p in inputs.posts}
    pairs = [
        c
        for c in to_judge(comparison)
        if model_stage_on(configuration) and all(k in authors for k in c.accounts)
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
        judgments = await judge(
            workspace_name, pairs, inputs.accounts, inputs.posts, samples
        )
    # Checked with the `high` suggestions still open from earlier refreshes:
    # accepting them all must not join two people either.
    found, demoted = suggest_from(comparison, retained, judgments)
    withdrawn = [pair for pair, j in judgments.items() if j.verdict == "different"]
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
        )
        await db.commit()
    logger.info(
        "Organized %s: %d accounts, %d records, %d suggestions (%d written),"
        + " %d judged by a model for %d tokens, in %.1fs",
        workspace_name,
        len(inputs.accounts),
        len(inputs.posts),
        len(found),
        written,
        len(judgments),
        sum(j.tokens for j in judgments.values()),
        elapsed,
    )
