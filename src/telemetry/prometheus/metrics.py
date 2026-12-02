"""Prometheus metrics for Honcho."""

from __future__ import annotations

import datetime
import logging
from collections.abc import Iterable, Iterator, Mapping
from enum import Enum
from typing import cast, final, get_args

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily
from starlette.requests import Request
from starlette.responses import Response

from src.config import REASONING_LEVELS, settings
from src.telemetry.tenant import TENANTLESS_CATEGORIES, current_tenant_id
from src.utils.types import walk_subclasses

disable_created_metrics()

logger = logging.getLogger(__name__)


class NamespacedCounter(Counter):
    def labels(self, **kwargs: str) -> NamespacedCounter:
        kwargs["namespace"] = cast(str, settings.METRICS.NAMESPACE)
        return super().labels(**kwargs)  # type: ignore[return-value]


class NamespacedGauge(Gauge):
    def labels(self, **kwargs: str) -> NamespacedGauge:
        kwargs["namespace"] = cast(str, settings.METRICS.NAMESPACE)
        return super().labels(**kwargs)  # type: ignore[return-value]


class NamespacedHistogram(Histogram):
    def labels(self, **kwargs: str) -> NamespacedHistogram:
        kwargs["namespace"] = cast(str, settings.METRICS.NAMESPACE)
        return super().labels(**kwargs)  # type: ignore[return-value]


class TenantScopedCounter(NamespacedCounter):
    """A counter whose value is attributable to one tenant.

    Injects ``tenant_id`` from the ambient tenant beside ``namespace`` (flag-off,
    ``TENANT_ID``). Empty when neither is set: Prometheus treats
    an empty label value as absent, so the flag-off series set is exactly the
    pre-tenancy one, and the startup zero-init (which runs with nothing bound)
    materializes the same children as before. Per-tenant children appear on first
    event; the domain is unbounded and deliberately never pre-created.
    """

    def labels(self, **kwargs: str) -> TenantScopedCounter:
        kwargs["tenant_id"] = current_tenant_id() or ""
        # ai: cast rather than `# type: ignore` — NamespacedCounter.labels is annotated with its concrete class, so Self does not propagate
        return cast(TenantScopedCounter, super().labels(**kwargs))


class TokenTypes(Enum):
    INPUT = "input"
    OUTPUT = "output"


class PaginationShimOutcomes(Enum):
    FIRST = "first"
    HIT = "hit"
    MISS = "miss"


class DeriverTaskTypes(Enum):
    INGESTION = "ingestion"
    SUMMARY = "summary"


class DeriverComponents(Enum):
    PROMPT = "prompt"
    MESSAGES = "messages"
    PREVIOUS_SUMMARY = "previous_summary"
    OUTPUT_TOTAL = "output_total"


class DialecticComponents(Enum):
    TOTAL = "total"


# Valid (token_type, component) pairs for deriver_tokens_processed, per task_type,
# used to zero-initialize counter children (see initialize_bounded_metrics).
# region ai
# NOT the cartesian product: input tokens only pair with input components, output
# only with OUTPUT_TOTAL, and PREVIOUS_SUMMARY occurs only for summary tasks
# (ingestion has no previous summary). Enumerating anything broader would fabricate
# impossible always-0 series (e.g. output/prompt, or ingestion/previous_summary).
# Explicit literal, drift-guarded by tests/telemetry/test_metric_zero_init.py.
# Sources: track_deriver_input_tokens (src/utils/tokens.py) + the OUTPUT_TOTAL sites
# in src/deriver/deriver.py and src/utils/summarizer.py.
# endregion
_DERIVER_TOKEN_COMBOS_BY_TASK: dict[str, tuple[tuple[str, str], ...]] = {
    DeriverTaskTypes.INGESTION.value: (
        (TokenTypes.INPUT.value, DeriverComponents.PROMPT.value),
        (TokenTypes.INPUT.value, DeriverComponents.MESSAGES.value),
        (TokenTypes.OUTPUT.value, DeriverComponents.OUTPUT_TOTAL.value),
    ),
    DeriverTaskTypes.SUMMARY.value: (
        (TokenTypes.INPUT.value, DeriverComponents.PROMPT.value),
        (TokenTypes.INPUT.value, DeriverComponents.MESSAGES.value),
        (TokenTypes.INPUT.value, DeriverComponents.PREVIOUS_SUMMARY.value),
        (TokenTypes.OUTPUT.value, DeriverComponents.OUTPUT_TOTAL.value),
    ),
}


api_requests_counter = NamespacedCounter(
    "api_requests",
    "Total API requests",
    ["namespace", "method", "endpoint", "status_code"],
)

# Per-route latency. Buckets are a geometric ladder spanning
# the full range of API classes
api_request_duration_seconds = NamespacedHistogram(
    "api_request_duration_seconds",
    "API request latency in seconds",
    ["namespace", "method", "endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1, 2, 5, 10, 20, 30, 60, 120),
)

messages_created_counter = TenantScopedCounter(
    "messages_created",
    "Total messages created",
    ["namespace", "tenant_id", "workspace_name"],
)

embed_now_tasks_shed_counter = NamespacedCounter(
    "embed_now_tasks_shed",
    "Immediate-embed background tasks skipped because MAX_PENDING_EMBED_TASKS was reached",
    ["namespace"],
)

ingest_records_counter = NamespacedCounter(
    "ingest_records",
    "Records received through the ingest API, by outcome (created, duplicate, rejected) and, for rejected records, reason",
    ["namespace", "outcome", "reason"],
)

pagination_offset_shim_counter = NamespacedCounter(
    "pagination_offset_shim",
    "Offset-paginated list requests served by the offset shim, by outcome: first (page 1, always a fresh query), hit (sought from a stored position) or miss (no stored position, so an OFFSET query)",
    ["namespace", "outcome"],
)

embed_now_tasks_in_flight_gauge = NamespacedGauge(
    "embed_now_tasks_in_flight",
    "Immediate-embed background tasks currently in flight for this process",
    ["namespace"],
)

# Sized against GRAPH_MAX_CONCLUSIONS; see docs/v3/contributing/configuration.mdx
graph_conclusions = NamespacedHistogram(
    "graph_conclusions",
    "Conclusions in each graph that GET /graph built",
    ["namespace"],
    buckets=(
        1_000,
        10_000,
        50_000,
        100_000,
        200_000,
        300_000,
        500_000,
        750_000,
        1_000_000,
    ),
)

graph_stage_seconds = NamespacedHistogram(
    "graph_stage_seconds",
    "Seconds each stage of GET /graph took: probe (the size check), wait (for "
    + "another graph build in this process), db, build and encode",
    ["namespace", "stage"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120),
)

graph_refused_counter = NamespacedCounter(
    "graph_refused",
    "GET /graph requests refused because the graph has more than "
    + "GRAPH_MAX_CONCLUSIONS conclusions",
    ["namespace"],
)

dialectic_calls_counter = TenantScopedCounter(
    "dialectic_calls",
    "Total dialectic calls",
    ["namespace", "tenant_id", "workspace_name", "reasoning_level"],
)

deriver_queue_items_processed_counter = TenantScopedCounter(
    "deriver_queue_items_processed",
    "Total deriver queue items processed",
    ["namespace", "tenant_id", "workspace_name", "task_type"],
)

deriver_tokens_processed_counter = TenantScopedCounter(
    "deriver_tokens_processed",
    "Total tokens processed by the deriver",
    ["namespace", "tenant_id", "task_type", "token_type", "component"],
)

SUMMARY_REJECTION_DEGENERATE = "degenerate_repetition"
SUMMARY_REJECTION_CONTENT_FILTERED = "content_filtered"

summary_rejections_counter = NamespacedCounter(
    "summary_rejections",
    "Total summaries rejected by validation before persistence",
    ["namespace", "summary_type", "reason"],
)

dialectic_tokens_processed_counter = TenantScopedCounter(
    "dialectic_tokens_processed",
    "Total tokens processed by the dialectic",
    ["namespace", "tenant_id", "token_type", "component", "reasoning_level"],
)

dreamer_tokens_processed_counter = TenantScopedCounter(
    "dreamer_tokens_processed",
    "Total tokens processed by the dreamer",
    ["namespace", "tenant_id", "specialist_name", "token_type"],
)

ORGANIZER_DECISIONS = ("identity",)
"""The organizer decisions a model makes: which accounts are one person."""

organizer_tokens_processed_counter = TenantScopedCounter(
    "organizer_tokens_processed",
    "Total tokens the auto-workspace organizer's model stage spent, every call counted",
    ["namespace", "tenant_id", "decision", "token_type"],
)

# CloudEvents emitter health metrics. Split intentional (sampled out) vs unintentional
# (dropped) so the dropped counter remains a real alert signal.
telemetry_events_emitted_counter = NamespacedCounter(
    "telemetry_events_emitted",
    "CloudEvents successfully placed on the emitter buffer",
    ["namespace", "type"],
)

telemetry_events_sampled_out_counter = NamespacedCounter(
    "telemetry_events_sampled_out",
    "CloudEvents intentionally dropped by HIGH_VOLUME_SAMPLE_RATE",
    ["namespace", "type"],
)

telemetry_events_dropped_counter = NamespacedCounter(
    "telemetry_events_dropped",
    "CloudEvents lost unintentionally (buffer_full or send_failed)",
    ["namespace", "reason"],
)

# region ai
# Emitted under MULTI_TENANT with no tenant bound, outside the categories that are
# tenant-less by construction. Non-zero means an emit site runs outside its bind
# scope. The event still ships, without a tenant attribute.
# endregion
telemetry_events_untenanted_counter = NamespacedCounter(
    "telemetry_events_untenanted",
    "CloudEvents emitted under MULTI_TENANT without a bound tenant",
    ["namespace", "type"],
)

telemetry_buffer_size_gauge = NamespacedGauge(
    "telemetry_buffer_size",
    "Current size of the CloudEvents emitter buffer",
    ["namespace"],
)

# Embedding backlog: MessageEmbedding rows still awaiting a vector
# (sync_state='pending').
# region ai
# Distinct from embed_now_tasks_in_flight (in-flight fast-path work in the API
# process) — this is the durable, DB-wide backlog the reconciler drains. Set only
# by DeriverMetricsPoller in API processes, each on its own timer; deriver pods
# export no series. Service-wide, not per-process — hence the help string's
# "never sum()".
# endregion
message_embeddings_pending_gauge = NamespacedGauge(
    "message_embeddings_pending",
    "MessageEmbedding rows awaiting embedding (sync_state='pending'). "
    + "Service-wide DB count, reported independently by every API replica — "
    + "aggregate with max(), never sum()",
    ["namespace"],
)

ingest_records_pending_gauge = NamespacedGauge(
    "ingest_records_pending",
    "Ingest records committed but not yet turned into queue work. "
    + "Service-wide DB count, reported independently by every API replica — "
    + "aggregate with max(), never sum()",
    ["namespace"],
)

backfill_pending_gauge = NamespacedGauge(
    "backfill_pending",
    "Rows still matching a backfill's pending predicate, by backfill name. "
    + "Service-wide DB count, reported independently by every replica running "
    + "the reconciler scheduler — aggregate with max() or avg(), never sum()",
    ["namespace", "task"],
)

message_embeddings_pending_due_gauge = NamespacedGauge(
    "message_embeddings_pending_due",
    "Pending MessageEmbedding rows past their retry backoff, so a sync attempt "
    + "is due. Service-wide DB count, reported independently by every API "
    + "replica — aggregate with max() or avg(), never sum()",
    ["namespace"],
)

deriver_outstanding_work_seconds_gauge = NamespacedGauge(
    "deriver_outstanding_work_seconds",
    "Seconds of outstanding deriver work, 0 when a deriver has nothing to do. "
    + "Service-wide DB value, reported independently by every API replica — "
    + "aggregate with max(), never sum()",
    ["namespace"],
)

deriver_queue_work_units_eligible_gauge = NamespacedGauge(
    "deriver_queue_work_units_eligible",
    "Work units a deriver could claim right now, ignoring stale claims. "
    + "Service-wide DB count, reported independently by every API replica — "
    + "aggregate with max() or avg(), never sum()",
    ["namespace"],
)

deriver_queue_work_units_excluded_gauge = NamespacedGauge(
    "deriver_queue_work_units_excluded",
    "Work units a deriver would claim but for their tenant being excluded, so "
    + "nothing will pick them up. Disjoint from deriver_queue_work_units_eligible. "
    + "Service-wide DB count, reported independently by every API replica — "
    + "aggregate with max() or avg(), never sum()",
    ["namespace"],
)

deriver_queue_work_units_excluded_by_tenant_gauge = NamespacedGauge(
    "deriver_queue_work_units_excluded_by_tenant",
    "Work units no deriver will claim because this tenant's derivation is paused. "
    + "A series exists only while the tenant is paused and has backlog; it is the "
    + "per-tenant breakdown of deriver_queue_work_units_excluded. Service-wide DB "
    + "count, reported independently by every API replica — aggregate with max() "
    + "or avg(), never sum()",
    ["namespace", "tenant_id"],
)

deriver_paused_tenants_gauge = NamespacedGauge(
    "deriver_paused_tenants",
    "Tenants whose derivation is paused in the registry, read on the "
    + "backlog-metrics poll. Every API replica reports the whole set — aggregate "
    + "with max(), never sum()",
    ["namespace"],
)

deriver_queue_work_units_claimed_gauge = NamespacedGauge(
    "deriver_queue_work_units_claimed",
    "Work units held by a claim refreshed inside the stale timeout, so work is "
    + "in flight. Service-wide DB count, reported independently by every API "
    + "replica — aggregate with max() or avg(), never sum()",
    ["namespace"],
)

# Per-tenant fairness (DERIVER_TENANT_FAIRNESS_METRICS). The claim runs on the
# service session with no tenant bound, so tenant_id is passed explicitly, never
# taken from TenantScopedCounter's ambient tenant.
deriver_claims_counter = NamespacedCounter(
    "deriver_claims",
    "Work units claimed, by the tenant they belong to",
    ["namespace", "tenant_id"],
)

deriver_claim_wait_seconds = NamespacedHistogram(
    "deriver_claim_wait_seconds",
    "Time from a work unit's oldest pending item to its claim, by tenant",
    ["namespace", "tenant_id"],
    buckets=(0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600),
)

deriver_inflight_units_gauge = NamespacedGauge(
    "deriver_inflight_units",
    "Work units held by a live claim, by tenant. A series exists only while the "
    + "tenant has work in flight. Service-wide DB count, reported independently by "
    + "every API replica — aggregate with max() or avg(), never sum()",
    ["namespace", "tenant_id"],
)

deriver_queue_items_pending_gauge = NamespacedGauge(
    "deriver_queue_items_pending",
    "Unprocessed queue rows, whether or not they are claimable yet. "
    + "Service-wide DB count, reported independently by every API replica — "
    + "aggregate with max() or avg(), never sum()",
    ["namespace"],
)

deriver_queue_oldest_pending_age_seconds_gauge = NamespacedGauge(
    "deriver_queue_oldest_pending_age_seconds",
    "Age of the oldest unprocessed queue row, 0 when the queue is empty. "
    + "Service-wide DB value, reported independently by every API replica — "
    + "aggregate with max() or avg(), never sum()",
    ["namespace"],
)

deriver_effective_worker_cap_gauge = NamespacedGauge(
    "deriver_effective_worker_cap",
    "Per-process worker concurrency after the DB-pool headroom derivation — "
    + "min(DERIVER_WORKERS, max(1, floor(WORKERS_PER_POOL_CONNECTION * pool "
    + "capacity))). Genuinely per-replica: sum() across deriver replicas is "
    + "total fleet worker capacity; min() below DERIVER_WORKERS means some "
    + "replica's pool, not config, is the binding cap",
    ["namespace"],
)

dreams_due_gauge = NamespacedGauge(
    "dreams_due",
    "Collections whose next dream is due and would actually run. "
    + "Service-wide DB count, reported independently by every API replica — "
    + "aggregate with max() or avg(), never sum()",
    ["namespace"],
)

deriver_metrics_last_success_timestamp_gauge = NamespacedGauge(
    "deriver_metrics_last_success_timestamp_seconds",
    "Unix time of the last successful deriver-metrics refresh in this replica. "
    + "Alert on time() minus this value; a frozen value means the poller stopped",
    ["namespace"],
)

# DB connection-pool health. The in-flight gauge counts statements actually
# executing on the wire, so checked_out minus in_flight reveals connections held
# but parked (the "idle in transaction during an external call" antipattern).
db_queries_in_flight_gauge = NamespacedGauge(
    "db_queries_in_flight",
    "DB statements currently executing on a connection for this instance",
    ["namespace", "instance_type"],
)

# Physical DB connections, tracked via SQLAlchemy connection-lifecycle events
# (see DBConnectionTracker in src/db.py) rather than the pool object, so they are
# visible under EVERY pool class — including NullPool, whose pool holds no records
# for the scrape-time db_pool_connections collector to read. Under QueuePool this
# roughly equals db_pool_connections{checked_in} + {checked_out}; its unique value
# is under NullPool, where that collector reads zero.
db_connections_open_gauge = NamespacedGauge(
    "db_connections_open",
    "Physical DB connections currently open by this instance, across all pool "
    + "classes (tracks concurrency of DB work under NullPool, pool occupancy "
    + "under QueuePool)",
    ["namespace", "instance_type"],
)

db_connections_established_counter = NamespacedCounter(
    "db_connections_established",
    "Physical DB connections established since process start. Under NullPool, "
    + "rate() approximates request rate (one connect per DB checkout)",
    ["namespace", "instance_type"],
)


@final
class PrometheusMetrics:
    _instance: PrometheusMetrics | None = None

    def __new__(cls) -> PrometheusMetrics:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _handle_metric_error(self, method_name: str, error: Exception) -> None:
        import sentry_sdk

        sentry_sdk.capture_exception(error)
        logger.warning(
            "Failed to record Prometheus metric in %s: %s", method_name, str(error)
        )

    def record_api_request(
        self,
        *,
        method: str,
        endpoint: str,
        status_code: str,
        duration_seconds: float,
    ) -> None:
        try:
            api_requests_counter.labels(
                method=method,
                endpoint=endpoint,
                status_code=status_code,
            ).inc()
            api_request_duration_seconds.labels(
                method=method,
                endpoint=endpoint,
            ).observe(duration_seconds)
        except Exception as e:
            self._handle_metric_error("record_api_request", e)

    def record_messages_created(
        self,
        *,
        count: int,
        workspace_name: str,
    ) -> None:
        try:
            messages_created_counter.labels(
                workspace_name=workspace_name,
            ).inc(count)
        except Exception as e:
            self._handle_metric_error("record_messages_created", e)

    def record_embed_now_task_shed(self) -> None:
        try:
            embed_now_tasks_shed_counter.labels().inc()
        except Exception as e:
            self._handle_metric_error("record_embed_now_task_shed", e)

    def record_ingest_records(self, *, outcome: str, reason: str, count: int) -> None:
        """Count ingest records by outcome; `reason` is "" unless rejected."""
        try:
            ingest_records_counter.labels(outcome=outcome, reason=reason).inc(count)
        except Exception as e:
            self._handle_metric_error("record_ingest_records", e)

    def record_pagination_offset_shim(self, outcome: PaginationShimOutcomes) -> None:
        try:
            pagination_offset_shim_counter.labels(outcome=outcome.value).inc()
        except Exception as e:
            self._handle_metric_error("record_pagination_offset_shim", e)

    def record_graph_built(
        self, *, conclusions: int, stages: Mapping[str, float]
    ) -> None:
        try:
            graph_conclusions.labels().observe(conclusions)
            for stage, seconds in stages.items():
                graph_stage_seconds.labels(stage=stage).observe(seconds)
        except Exception as e:
            self._handle_metric_error("record_graph_built", e)

    def record_graph_refused(self) -> None:
        try:
            graph_refused_counter.labels().inc()
        except Exception as e:
            self._handle_metric_error("record_graph_refused", e)

    def set_embed_now_tasks_in_flight(self, count: int) -> None:
        try:
            embed_now_tasks_in_flight_gauge.labels().set(count)
        except Exception as e:
            self._handle_metric_error("set_embed_now_tasks_in_flight", e)

    def set_deriver_effective_worker_cap(self, count: int) -> None:
        try:
            deriver_effective_worker_cap_gauge.labels().set(count)
        except Exception as e:
            self._handle_metric_error("set_deriver_effective_worker_cap", e)

    def record_dialectic_call(
        self,
        *,
        workspace_name: str,
        reasoning_level: str,
    ) -> None:
        try:
            dialectic_calls_counter.labels(
                workspace_name=workspace_name,
                reasoning_level=reasoning_level,
            ).inc()
        except Exception as e:
            self._handle_metric_error("record_dialectic_call", e)

    def record_deriver_claims(
        self, claims: Iterable[tuple[str | None, datetime.datetime]]
    ) -> None:
        """Count each claimed unit and its wait, from (tenant_id, oldest_created_at)."""
        try:
            now = datetime.datetime.now(datetime.UTC)
            for tenant_id, oldest_created_at in claims:
                tenant = tenant_id or ""
                deriver_claims_counter.labels(tenant_id=tenant).inc()
                deriver_claim_wait_seconds.labels(tenant_id=tenant).observe(
                    max(0.0, (now - oldest_created_at).total_seconds())
                )
        except Exception as e:
            self._handle_metric_error("record_deriver_claims", e)

    def record_deriver_queue_item(
        self,
        *,
        count: int,
        workspace_name: str,
        task_type: str,
    ) -> None:
        try:
            deriver_queue_items_processed_counter.labels(
                workspace_name=workspace_name,
                task_type=task_type,
            ).inc(count)
        except Exception as e:
            self._handle_metric_error("record_deriver_queue_item", e)

    def record_deriver_tokens(
        self,
        *,
        count: int,
        task_type: str,
        token_type: str,
        component: str,
    ) -> None:
        try:
            deriver_tokens_processed_counter.labels(
                task_type=task_type,
                token_type=token_type,
                component=component,
            ).inc(count)
        except Exception as e:
            self._handle_metric_error("record_deriver_tokens", e)

    def record_summary_rejection(self, *, summary_type: str, reason: str) -> None:
        try:
            summary_rejections_counter.labels(
                summary_type=summary_type, reason=reason
            ).inc()
        except Exception as e:
            self._handle_metric_error("record_summary_rejection", e)

    def record_dialectic_tokens(
        self,
        *,
        count: int,
        token_type: str,
        component: str,
        reasoning_level: str,
    ) -> None:
        try:
            dialectic_tokens_processed_counter.labels(
                token_type=token_type,
                component=component,
                reasoning_level=reasoning_level,
            ).inc(count)
        except Exception as e:
            self._handle_metric_error("record_dialectic_tokens", e)

    def record_dreamer_tokens(
        self,
        *,
        count: int,
        specialist_name: str,
        token_type: str,
    ) -> None:
        try:
            dreamer_tokens_processed_counter.labels(
                specialist_name=specialist_name,
                token_type=token_type,
            ).inc(count)
        except Exception as e:
            self._handle_metric_error("record_dreamer_tokens", e)

    def record_organizer_tokens(
        self, *, count: int, decision: str, token_type: str
    ) -> None:
        try:
            organizer_tokens_processed_counter.labels(
                decision=decision, token_type=token_type
            ).inc(count)
        except Exception as e:
            self._handle_metric_error("record_organizer_tokens", e)

    def record_telemetry_event_emitted(self, *, event_type: str) -> None:
        try:
            telemetry_events_emitted_counter.labels(type=event_type).inc()
        except Exception as e:
            self._handle_metric_error("record_telemetry_event_emitted", e)

    def record_telemetry_event_sampled_out(self, *, event_type: str) -> None:
        try:
            telemetry_events_sampled_out_counter.labels(type=event_type).inc()
        except Exception as e:
            self._handle_metric_error("record_telemetry_event_sampled_out", e)

    def record_telemetry_event_dropped(self, *, reason: str) -> None:
        # Reason is one of "buffer_full" | "send_failed".
        try:
            telemetry_events_dropped_counter.labels(reason=reason).inc()
        except Exception as e:
            self._handle_metric_error("record_telemetry_event_dropped", e)

    def record_telemetry_event_untenanted(self, *, event_type: str) -> None:
        try:
            telemetry_events_untenanted_counter.labels(type=event_type).inc()
        except Exception as e:
            self._handle_metric_error("record_telemetry_event_untenanted", e)

    def _touch(self, counter: NamespacedCounter, **labels: str) -> None:
        """Pre-create a counter child series at 0 without incrementing it."""
        # region ai
        # A labeled Prometheus counter exports no time series until its first
        # ``labels(...)`` call, so pre-touching a child keeps it present at 0 — a
        # missing series then signals a broken scrape rather than "no events".
        # Fail-soft (like the recorders): a bad init must never crash startup.
        # endregion
        try:
            counter.labels(**labels)
        except Exception as e:
            self._handle_metric_error("_touch", e)

    def initialize_telemetry_dropped_metrics(self, *, reasons: list[str]) -> None:
        """Pre-create telemetry_events_dropped ``(namespace, reason)`` children at 0.

        Args:
            reasons: The reason label values the calling emitter can produce.
        """
        # region ai
        # The metric stays invisible in Prometheus/Grafana until an event is actually
        # dropped, so materializing the children at startup keeps it present at 0 — a
        # missing series then means a broken scrape, not "no drops" (see _touch).
        #
        # Called per-emitter from ``TelemetryEmitter.start()`` rather than hoisted into
        # the process-level ``initialize_bounded_metrics``: the trace emitter (whose
        # reasons carry a ``trace_`` prefix) only exists when ``TRACE_PAYLOADS_ENABLED``
        # is set, so hoisting would fabricate ``trace_*`` series on deployments that run
        # with tracing off.
        # endregion
        if not settings.METRICS.ENABLED:
            return

        for reason in reasons:
            self._touch(telemetry_events_dropped_counter, reason=reason)

    def initialize_bounded_metrics(self, *, instance_type: str) -> None:
        """Pre-create bounded-label counter children at 0 for this process, so an
        absent series means a broken scrape rather than "nothing happened".

        Note: the DB-instrumentation metrics (db_queries_in_flight,
        db_connections_open, db_connections_established) are NOT initialized here —
        they zero-init via the pre-resolved labeled children in their register_db_*
        functions in src/db.py, so an auditor should not read them as forgotten.

        Args:
            instance_type: "api" or "deriver" — selects the process-specific
                counters. Event-type and buffer metrics are initialized in both.
        """
        # region ai
        # A Prometheus counter does not exist until its first increment, so a
        # never-yet-incremented metric is indistinguishable from a broken scrape:
        # you cannot graph or alert on a series that is absent. Materializing the
        # children at 0 inverts that — a missing series now means something is wrong,
        # and "no events" reads as a flat 0 instead of a gap.
        #
        # That only holds for label sets we can enumerate honestly, so a metric is
        # initialized here only when its full label domain is bounded, enumerable at
        # startup, and actually emitted by THIS process. High-cardinality labels
        # (endpoint, workspace_name) and impossible label tuples are deliberately left
        # absent — fabricating a permanently-0 series that no code path can ever
        # increment is the same lie in the other direction.
        #
        # Multi-instance safety splits the metrics here into three buckets:
        #
        # 1. instance-scoped (``telemetry_buffer_size``, ``embed_now_tasks_in_flight``)
        #    — per-process by nature, so any aggregation is meaningful and zero-init is
        #    unambiguously right.
        # 2. service-scoped additive (the token counters, ``telemetry_events_emitted``)
        #    — each instance holds a partial count and ``sum()`` reconstructs the whole,
        #    so multi-instance safe.
        # 3. service-scoped non-additive — every instance reports the whole service's
        #    value, so the instances are N witnesses to one fact rather than N parts of
        #    one whole. ``sum()`` is therefore never correct here: it scales with the
        #    replica count. Scale-preserving aggregations (``max()``, ``avg()``,
        #    quantiles) ARE correct, but only while the witnesses disagree by a bounded
        #    amount — which requires every instance to refresh on its own timer (see
        #    ``message_embeddings_pending``, refreshed per API replica by
        #    ``DeriverMetricsPoller``). A bucket-3 metric that cannot
        #    meet that bar does not belong in the app at all — it belongs in an exporter
        #    that yields exactly one series.
        #
        # Prometheus stamps ``instance``/``job`` at scrape time, which is why buckets 1
        # and 2 need no special handling. ``telemetry_events_dropped`` is handled
        # separately, per-emitter, in ``TelemetryEmitter.start()`` (prefix-dependent).
        # endregion
        if not settings.METRICS.ENABLED:
            return

        # ai: lazy import avoids an import-time cycle (metrics is imported widely)
        from src.telemetry.events import ALL_EVENT_TYPES, HIGH_VOLUME_EVENT_TYPES

        # region ai
        # Common: both processes run a TelemetryEmitter, so both emit their own subset
        # of event types. The domain is bounded/low-cardinality (~21 types), so init
        # the full set in each process rather than maintain a fragile
        # per-event-type -> process map.
        # endregion
        for event_type in ALL_EVENT_TYPES:
            self._touch(telemetry_events_emitted_counter, type=event_type)
        for event_type in HIGH_VOLUME_EVENT_TYPES:
            self._touch(telemetry_events_sampled_out_counter, type=event_type)
        # region ai
        # Untenanted: every type that CAN carry a tenant, and only under MULTI_TENANT,
        # the one mode that can increment it. Flag-off instances and the tenant-less
        # categories are excluded on purpose: a permanently-0 series for a counter
        # that never increments would be the fabrication the docstring above rules out.
        # endregion
        if settings.MULTI_TENANT:
            from src.telemetry.events.base import BaseEvent

            for event_cls in walk_subclasses(BaseEvent):
                event_type_value = getattr(event_cls, "_event_type", None)
                if event_type_value is None:
                    continue
                if event_cls.category() in TENANTLESS_CATEGORIES:
                    continue
                self._touch(telemetry_events_untenanted_counter, type=event_type_value)
        self.set_telemetry_buffer_size(size=0)

        if instance_type == "api":
            # dialectic tokens: token_type x component(total) x reasoning_level
            for token_type in TokenTypes:
                for level in REASONING_LEVELS:
                    self._touch(
                        dialectic_tokens_processed_counter,
                        token_type=token_type.value,
                        component=DialecticComponents.TOTAL.value,
                        reasoning_level=level,
                    )
            # ai: embed_now fast path runs as an API-process background task
            self._touch(embed_now_tasks_shed_counter)
            self._touch(graph_refused_counter)
            # The ingest route runs in the API process: every outcome, and every
            # rejection reason for the rejected outcome.
            from src.schemas.api import IngestRejectionReason

            self._touch(ingest_records_counter, outcome="created", reason="")
            self._touch(ingest_records_counter, outcome="duplicate", reason="")
            for reason in get_args(IngestRejectionReason):
                self._touch(ingest_records_counter, outcome="rejected", reason=reason)
            self.set_embed_now_tasks_in_flight(0)
            # ai: only processes that can take the shim path emit it (see src/utils/pagination.py)
            if settings.CACHE.ENABLED and settings.CACHE.PAGINATION_OFFSET_SHIM:
                for outcome in PaginationShimOutcomes:
                    self._touch(pagination_offset_shim_counter, outcome=outcome.value)

            self.set_deriver_metrics()
            self.set_deriver_outstanding_work(seconds=0)
            self.set_dreams_due(count=0)
            # ai: flag-off this process never emits it, so no series is fabricated
            if settings.MULTI_TENANT:
                self.set_paused_tenants(count=0)

            if settings.DERIVER.SCHEDULER == "api":
                self._initialize_backfill_pending()

        elif instance_type == "deriver":
            # deriver tokens: only the valid (token_type, component) tuples per
            # task_type (see _DERIVER_TOKEN_COMBOS_BY_TASK).
            for task_type_value, combos in _DERIVER_TOKEN_COMBOS_BY_TASK.items():
                for token_type_value, component_value in combos:
                    self._touch(
                        deriver_tokens_processed_counter,
                        task_type=task_type_value,
                        token_type=token_type_value,
                        component=component_value,
                    )
            # dreamer tokens: specialist_name x token_type.
            # region ai
            # Names come from the concrete BaseSpecialist subclasses (walked recursively
            # via walk_subclasses) so a new specialist can't silently miss init.
            # endregion
            from src.dreamer.specialists import BaseSpecialist

            for specialist in walk_subclasses(BaseSpecialist):
                for token_type in TokenTypes:
                    self._touch(
                        dreamer_tokens_processed_counter,
                        specialist_name=specialist.name,
                        token_type=token_type.value,
                    )
            # organizer tokens: decision x token_type (the organize task runs here).
            for decision in ORGANIZER_DECISIONS:
                for token_type in TokenTypes:
                    self._touch(
                        organizer_tokens_processed_counter,
                        decision=decision,
                        token_type=token_type.value,
                    )
            # summary rejections: summary_type x reason.
            for summary_type in ("short", "long"):
                for reason in (
                    SUMMARY_REJECTION_DEGENERATE,
                    SUMMARY_REJECTION_CONTENT_FILTERED,
                ):
                    self._touch(
                        summary_rejections_counter,
                        summary_type=summary_type,
                        reason=reason,
                    )
            if settings.DERIVER.SCHEDULER == "deriver":
                self._initialize_backfill_pending()

    def _initialize_backfill_pending(self) -> None:
        """Zero-init ``backfill_pending`` for every registered backfill."""
        from src.reconciler.backfill import BACKFILLS

        for name in BACKFILLS:
            self.set_backfill_pending(task=name, count=0)

    def set_telemetry_buffer_size(self, *, size: int) -> None:
        try:
            telemetry_buffer_size_gauge.labels().set(size)
        except Exception as e:
            self._handle_metric_error("set_telemetry_buffer_size", e)

    def set_backfill_pending(self, *, task: str, count: int) -> None:
        try:
            backfill_pending_gauge.labels(task=task).set(count)
        except Exception as e:
            self._handle_metric_error("set_backfill_pending", e)

    def set_deriver_metrics(
        self,
        *,
        eligible_work_units: int = 0,
        excluded_work_units: int = 0,
        excluded_work_units_by_tenant: Mapping[str, int] | None = None,
        claimed_work_units: int = 0,
        inflight_units_by_tenant: Mapping[str, int] | None = None,
        pending_items: int = 0,
        oldest_pending_age_seconds: float = 0.0,
        embeddings_pending: int = 0,
        embeddings_pending_due: int = 0,
        ingest_pending: int = 0,
    ) -> None:
        try:
            deriver_queue_work_units_eligible_gauge.labels().set(eligible_work_units)
            deriver_queue_work_units_excluded_gauge.labels().set(excluded_work_units)
            # region ai
            # Rebuilt from scratch each pass: a tenant that resumed (or drained)
            # must lose its series, or the dashboard shows a pause that ended.
            # Gauge.clear() drops every child, so the set is exactly this pass's.
            # endregion
            deriver_queue_work_units_excluded_by_tenant_gauge.clear()
            for tenant_id, count in (excluded_work_units_by_tenant or {}).items():
                deriver_queue_work_units_excluded_by_tenant_gauge.labels(
                    tenant_id=tenant_id
                ).set(count)
            deriver_queue_work_units_claimed_gauge.labels().set(claimed_work_units)
            # region ai
            # None means the fairness flag is off, so the gauge keeps no series at
            # all. Otherwise rebuilt each pass, like the excluded-by-tenant gauge:
            # a tenant whose work finished must lose its series.
            # endregion
            if inflight_units_by_tenant is not None:
                deriver_inflight_units_gauge.clear()
                for tenant_id, count in inflight_units_by_tenant.items():
                    deriver_inflight_units_gauge.labels(tenant_id=tenant_id).set(count)
            deriver_queue_items_pending_gauge.labels().set(pending_items)
            deriver_queue_oldest_pending_age_seconds_gauge.labels().set(
                oldest_pending_age_seconds
            )
            message_embeddings_pending_gauge.labels().set(embeddings_pending)
            message_embeddings_pending_due_gauge.labels().set(embeddings_pending_due)
            ingest_records_pending_gauge.labels().set(ingest_pending)
        except Exception as e:
            self._handle_metric_error("set_deriver_metrics", e)

    def set_paused_tenants(self, *, count: int) -> None:
        try:
            deriver_paused_tenants_gauge.labels().set(count)
        except Exception as e:
            self._handle_metric_error("set_paused_tenants", e)

    def set_deriver_outstanding_work(self, *, seconds: float) -> None:
        try:
            deriver_outstanding_work_seconds_gauge.labels().set(seconds)
        except Exception as e:
            self._handle_metric_error("set_deriver_outstanding_work", e)

    def set_dreams_due(self, *, count: int) -> None:
        try:
            dreams_due_gauge.labels().set(count)
        except Exception as e:
            self._handle_metric_error("set_dreams_due", e)

    def set_deriver_metrics_last_success(self, *, timestamp: float) -> None:
        try:
            deriver_metrics_last_success_timestamp_gauge.labels().set(timestamp)
        except Exception as e:
            self._handle_metric_error("set_deriver_metrics_last_success", e)


prometheus_metrics = PrometheusMetrics()


class DBPoolCollector:
    """Scrape-time collector for SQLAlchemy connection-pool stats.

    Computed live on each /metrics scrape from the async engine's pool, so it
    is always current with no background task or sampling lag. One instance is
    registered per process (the API server or a deriver worker).
    """

    def __init__(self, instance_type: str) -> None:
        # instance_type: "api" | "deriver"
        self.instance_type: str = instance_type

    def collect(self) -> Iterator[GaugeMetricFamily]:
        namespace = settings.METRICS.NAMESPACE or ""
        gauge = GaugeMetricFamily(
            "db_pool_connections",
            "DB connections held by this instance, by pool state",
            labels=["namespace", "instance_type", "state"],
        )
        # Fail soft: Prometheus aborts the entire scrape (dropping ALL metrics)
        # if any collector raises, so never let a pool/import hiccup here sink
        # the whole /metrics response.
        try:
            # Lazy import to avoid an import cycle at module load (db imports
            # config, telemetry is imported widely). Reads engine.pool directly.
            from src.db import get_pool_stats

            stats = get_pool_stats()
        except Exception:
            logger.warning("Failed to collect DB pool stats", exc_info=True)
            stats = {}
        for state, value in stats.items():
            gauge.add_metric([namespace, self.instance_type, state], value)
        yield gauge


_db_pool_collector_registered = False


def register_db_pool_collector(instance_type: str) -> None:
    """Register the DB pool collector once per process (no-op if metrics off)."""
    global _db_pool_collector_registered
    if _db_pool_collector_registered or not settings.METRICS.ENABLED:
        return
    REGISTRY.register(DBPoolCollector(instance_type))
    _db_pool_collector_registered = True


async def metrics_endpoint(_request: Request) -> Response:
    if not settings.METRICS.ENABLED:
        return Response("Metrics are disabled", status_code=404)
    try:
        return Response(
            content=generate_latest(REGISTRY),
            media_type=CONTENT_TYPE_LATEST,
        )
    except Exception as e:
        logger.error(f"Failed to generate metrics: {e}", exc_info=True)
        return Response("Failed to generate metrics", status_code=500)
