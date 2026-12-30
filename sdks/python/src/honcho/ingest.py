"""Batching shared by the sync and async ``ingest`` methods."""

from __future__ import annotations

import datetime
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from .api_types import (
    IngestRecord,
    IngestRecordDelete,
    IngestRecordResult,
    IngestResponse,
    parse_ingest_record,
)

# Records per request: the most the ingest route takes at once.
INGEST_BATCH_SIZE = 100


def ingest_batches(
    records: Iterable[IngestRecord | IngestRecordDelete | Mapping[str, Any]],
) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    """Yield ``(offset, batch)`` pairs of request-ready records.

    Each record is validated as it is read, so a bad record raises before its
    batch is sent, and an iterator is read lazily, one batch at a time.
    """
    batch: list[dict[str, Any]] = []
    offset = 0
    for record in records:
        model = parse_ingest_record(record)
        batch.append(model.model_dump(mode="json", exclude_none=True))
        if len(batch) == INGEST_BATCH_SIZE:
            yield offset, batch
            offset += len(batch)
            batch = []
    if batch:
        yield offset, batch


def offset_results(data: Any, offset: int) -> list[IngestRecordResult]:
    """Parse one batch's response, with indexes counted across all batches."""
    return [
        result.model_copy(update={"index": result.index + offset})
        for result in IngestResponse.model_validate(data).records
    ]


def derive_body(
    source: str | None,
    source_instance: str | None,
    created_before: datetime.datetime | None,
) -> dict[str, Any] | None:
    """The derive call's body; none without filters, so it releases everything."""
    body = {
        "source": source,
        "source_instance": source_instance,
        "created_before": created_before.isoformat() if created_before else None,
    }
    body = {key: value for key, value in body.items() if value is not None}
    return body or None


def estimate_query(
    days: Sequence[int] | None, source: str | None, source_instance: str | None
) -> dict[str, Any]:
    """The estimate call's query; the server's defaults for what is left out."""
    query: dict[str, Any] = {}
    if days is not None:
        query["days"] = list(days)
    if source is not None:
        query["source"] = source
    if source_instance is not None:
        query["source_instance"] = source_instance
    return query
