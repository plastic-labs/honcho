"""The end of an auto workspace's dry run, per source instance.

An auto workspace starts in its dry run: records can be imported, reviewed,
edited and deleted, and nothing reads them to build memory. Each source
instance (`source`, `source_instance`) has a dry run of its own, which ends the
first time a derive takes that source's records on their own:

- `POST /ingest/derive` with `source` (and `source_instance`) releasing records;
- an ingest batch of that source's records sent with `derive: "now"` (deletes
  alone derive nothing).

Every source's dry run ends at once, the sources the workspace hasn't seen yet
included, the first time something derives the workspace as a whole:

- `POST /ingest/derive` without `source`;
- a message written through the regular message routes;
- a dream scheduled by hand.

A dry run ends once and for good: an `ingest_derived_sources` row, or for
every source `workspaces.ingest_derived_at`, is written and never removed but
with the workspace, since a reset doesn't undo memory already built. After a
source's dry run, edits and deletes of its imported records are refused, its
`derive: "auto"` records queue, and its accounts first seen are held for
review. A link moves stored records only while every source of the accounts it
moves is still in its dry run.

`end_dry_run` runs in its own transaction holding the workspace fence
exclusive, before the work that ends the dry run is queued. An ingest batch reads
the state under the shared fence, so it either finishes before the end or sees
it: an edit can't land after memory work has been queued, and a batch that
resolved `auto` to "later" commits its records before a derive call looks for
them.

Experimental, like the rest of ingest.
"""

import datetime
from collections.abc import Iterable
from dataclasses import dataclass

from nanoid import generate as generate_nanoid
from sqlalchemy import func, select, union, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.crud.ingest_fence import take_workspace_fence

SourceKey = tuple[str, str]
"""A source instance: (`source`, `source_instance`)."""


@dataclass(frozen=True)
class DryRun:
    """Which of a workspace's source instances are still in their dry run."""

    workspace_id: str
    auto: bool
    # When every source's dry run ended at once; None while any can be on.
    derived_at: datetime.datetime | None
    # The source instances whose dry run ended on their own.
    ended: frozenset[SourceKey]

    def on(self, source: str, source_instance: str) -> bool:
        """Whether this source instance is still in its dry run."""
        return (
            self.auto
            and self.derived_at is None
            and (source, source_instance) not in self.ended
        )

    def on_for_all(self, sources: Iterable[SourceKey]) -> bool:
        """Whether every one of these source instances is still in its dry run."""
        return self.auto and self.derived_at is None and not (self.ended & set(sources))

    @property
    def untouched(self) -> bool:
        """An auto workspace no derive has taken anything from yet."""
        return self.auto and self.derived_at is None and not self.ended


async def read_dry_run(db: AsyncSession, workspace_name: str) -> DryRun | None:
    """The workspace's dry run state, or None when it doesn't exist.

    Read under the workspace fence to act on it: ending a dry run takes the
    fence exclusive.
    """
    tenant_id = models.scoped_tenant_id()
    workspace = models.Workspace
    row = (
        await db.execute(
            select(
                workspace.id, workspace.auto_enabled_at, workspace.ingest_derived_at
            ).where(workspace.tenant_id == tenant_id, workspace.name == workspace_name)
        )
    ).one_or_none()
    if row is None:
        return None
    ended: frozenset[SourceKey] = frozenset()
    if row.auto_enabled_at is not None and row.ingest_derived_at is None:
        derived = models.IngestDerivedSource
        ended = frozenset(
            (source, source_instance)
            for source, source_instance in (
                await db.execute(
                    select(derived.source, derived.source_instance).where(
                        derived.tenant_id == tenant_id,
                        derived.workspace_name == workspace_name,
                    )
                )
            ).tuples()
        )
    return DryRun(
        workspace_id=row.id,
        auto=row.auto_enabled_at is not None,
        derived_at=row.ingest_derived_at,
        ended=ended,
    )


async def workspace_sources(
    db: AsyncSession,
    workspace_name: str,
    source: str | None = None,
    source_instance: str | None = None,
) -> set[SourceKey]:
    """The source instances the workspace has records or a follower of.

    With `source`, only its instances; with `source_instance` too, that one
    instance alone. Without `source`, the instances whose dry run has ended
    count too, so every one a status lists is there.
    """
    if source is not None and source_instance is not None:
        return {(source, source_instance)}
    tenant_id = models.scoped_tenant_id()
    record = models.IngestRecord
    state = models.IngestSyncState
    derived = models.IngestDerivedSource
    queries = [
        select(model.source, model.source_instance).where(
            model.tenant_id == tenant_id,
            model.workspace_name == workspace_name,
            *([model.source == source] if source is not None else []),
        )
        for model in (
            (record, state) if source is not None else (record, state, derived)
        )
    ]
    rows = await db.execute(union(*queries))
    return {(s, i) for s, i in rows.tuples()}


async def end_dry_run(
    db: AsyncSession,
    workspace_name: str,
    sources: Iterable[SourceKey] | None = None,
) -> str | None:
    """End the dry run of `sources`, or with None of every source at once.

    Call at the start of a transaction, holding no locks. A workspace that isn't
    auto, is gone, or has nothing left to end is only read: the caller's
    transaction carries on. Otherwise this commits that transaction, ends the
    dry runs in one of its own holding the exclusive workspace fence, and
    commits.

    Returns the workspace's ID, or None when it's gone. A caller that queues
    memory work later passes it to `still_the_workspace` under the shared
    fence, so work for a workspace deleted and created again since (perhaps as
    an auto workspace, in a new dry run) isn't queued.
    """
    state = await read_dry_run(db, workspace_name)
    if state is None:
        return None
    if not state.auto or state.derived_at is not None:
        return state.workspace_id
    missing = None if sources is None else sorted(set(sources) - state.ended)
    if missing == []:
        return state.workspace_id
    await db.commit()
    await take_workspace_fence(db, workspace_name, mode="exclusive")
    tenant_id = models.scoped_tenant_id()
    workspace = models.Workspace
    if missing is None:
        await db.execute(
            update(workspace)
            .where(
                workspace.tenant_id == tenant_id,
                # The workspace read above, not one created again under its name.
                workspace.id == state.workspace_id,
                workspace.ingest_derived_at.is_(None),
            )
            .values(ingest_derived_at=func.statement_timestamp())
            .execution_options(synchronize_session=False)
        )
    elif await db.scalar(
        select(workspace.id).where(
            workspace.tenant_id == tenant_id,
            workspace.id == state.workspace_id,
            workspace.ingest_derived_at.is_(None),
        )
    ):
        # The workspace read above, still in a dry run: one created again under
        # its name since is left alone.
        await db.execute(
            pg_insert(models.IngestDerivedSource)
            .values(
                [
                    {
                        "tenant_id": tenant_id,
                        "id": generate_nanoid(),
                        "workspace_name": workspace_name,
                        "source": source,
                        "source_instance": source_instance,
                    }
                    for source, source_instance in missing
                ]
            )
            .on_conflict_do_nothing(constraint="uq_ingest_derived_sources_source")
        )
    await db.commit()
    return state.workspace_id


async def still_the_workspace(
    db: AsyncSession, workspace_name: str, workspace_id: str
) -> bool:
    """Whether the workspace is still the one `end_dry_run` ended; takes the shared fence.

    Call in the transaction that queues the memory work, before any row lock:
    the fence held to its commit keeps the workspace from being deleted and
    created again until then.
    """
    await take_workspace_fence(db, workspace_name, mode="shared")
    current = await db.scalar(
        select(models.Workspace.id).where(
            models.Workspace.tenant_id == models.scoped_tenant_id(),
            models.Workspace.name == workspace_name,
        )
    )
    return current == workspace_id


__all__ = [
    "DryRun",
    "SourceKey",
    "end_dry_run",
    "read_dry_run",
    "still_the_workspace",
    "workspace_sources",
]
