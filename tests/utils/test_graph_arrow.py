"""Graph rows become columns, and columns become an Arrow stream, with no database."""

import asyncio
from array import array
from datetime import UTC, date, datetime
from typing import Any, cast

import pytest
from arro3.core import DataType, Table
from arro3.io import read_ipc_stream
from sqlalchemy.dialects import postgresql

from src import models
from src.crud.graph import (
    DELETED,
    OUTSIDE,
    ROW_FINGERPRINT,
    ROW_LINK,
    ROW_MISSING,
    ROW_NODE,
    ROW_SCOPE,
    UNKNOWN,
    GraphColumns,
    GraphFingerprint,
    GraphSlice,
    _graph_statement,  # pyright: ignore[reportPrivateUsage]
    _with_fingerprint,  # pyright: ignore[reportPrivateUsage]
    build_graph_columns,
    summarize_days,
    take_fingerprint,
)
from src.exceptions import ValidationException
from src.routers import graph as graph_router
from src.routers.graph import (
    RETRY_AFTER_MAX,
    BuildSlot,
    GraphBusy,
    described,
    etag_matches,
    etag_of,
    retry_after,
)
from src.utils import graph_arrow
from src.utils.graph_arrow import MEDIA_TYPE, encode_graph

LIMIT = 1_000


def _node(
    doc_id: str,
    created_us: int,
    *,
    level: str = "explicit",
    observer: str = "alice",
    observed: str = "bob",
    session: str | None = None,
    copied_from: str | None = None,
    times_derived: int = 0,
) -> tuple[Any, ...]:
    is_copy = copied_from is not None
    return (
        ROW_NODE,
        doc_id,
        observer,
        observed,
        level,
        session,
        copied_from,
        created_us,
        times_derived,
        is_copy,
    )


def _link(derived: str, position: int, source: str) -> tuple[Any, ...]:
    return (ROW_LINK, derived, None, None, None, None, source, None, position, None)


def _missing(source: str, source_class: int) -> tuple[Any, ...]:
    return (ROW_MISSING, None, None, None, None, None, source, None, source_class, None)


def _scope(name: str) -> tuple[Any, ...]:
    return (ROW_SCOPE, None, name, None, None, None, None, None, None, None)


def _values(column: Any) -> list[Any]:
    # arro3's stub says to_pylist returns an ndarray; it returns a list
    values: object = column.to_pylist()
    assert isinstance(values, list)
    return cast("list[Any]", values)


def _decode(body: bytes) -> dict[str, list[Any]]:
    table = Table.from_batches(list(read_ipc_stream(body)))
    return {name: _values(table.column(name)) for name in table.column_names}


def test_conclusions_are_ordered_by_creation_time_then_id():
    rows = [_node("c", 20), _node("b", 10), _node("a", 10)]
    cols = build_graph_columns(rows, LIMIT)
    assert cols.ids == ["a", "b", "c"]
    assert list(cols.created_us) == [10, 10, 20]


def test_sources_follow_their_position_and_missing_sources_are_counted():
    rows = [
        _node("root", 1),
        _node("other", 2),
        _node("derived", 3, level="deductive"),
        _link("derived", 1, "root"),
        _link("derived", 0, "other"),
        _link("derived", 2, "outside"),
        _link("derived", 3, "gone"),
        _link("derived", 4, "never"),
        _link("derived", 5, "unclassed"),
        _missing("outside", OUTSIDE),
        _missing("gone", DELETED),
        _missing("never", UNKNOWN),
    ]
    cols = build_graph_columns(rows, LIMIT)
    d = cols.ids.index("derived")
    start, end = cols.source_offsets[d], cols.source_offsets[d + 1]
    assert list(cols.source_targets[start:end]) == [1, 0]
    # a missing source with no class row counts as unknown
    assert (
        cols.unresolved_outside[d],
        cols.unresolved_deleted[d],
        cols.unresolved_unknown[d],
    ) == (1, 1, 2)


def test_lineage_says_how_much_of_a_conclusions_sources_resolved():
    rows = [
        _node("root", 1),
        _node("complete", 2, level="deductive"),
        _node("partial", 3, level="inductive"),
        _node("lonely", 4, level="deductive"),
        _node("explicit-partial", 5),
        _link("complete", 0, "root"),
        _link("partial", 0, "root"),
        _link("partial", 1, "gone"),
        _link("explicit-partial", 0, "gone"),
        _missing("gone", DELETED),
    ]
    cols = build_graph_columns(rows, LIMIT)
    assert dict(zip(cols.ids, cols.lineage, strict=True)) == {
        "root": "not_applicable",
        "complete": "complete",
        "partial": "partial",
        "lonely": "unknown",
        "explicit-partial": "partial",
    }


def test_scope_observers_and_copies():
    rows = [
        _node("original", 1),
        _node("copy", 2, observer="scope.team", copied_from="original"),
        _node("orphan", 3, observer="scope.team", copied_from="missing"),
        _scope("scope.team"),
    ]
    cols = build_graph_columns(rows, LIMIT)
    assert cols.observer_kinds == ["peer", "scope", "scope"]
    assert cols.is_copy == [False, True, True]
    assert cols.copied_from == [None, 0, None]


def test_a_graph_at_the_limit_builds_and_one_past_it_is_refused():
    rows = [_node("a", 1), _node("b", 2), _node("c", 3)]
    assert len(build_graph_columns(rows, 3).ids) == 3
    with pytest.raises(ValidationException, match="more than 2 conclusions"):
        build_graph_columns(rows, 2)


def test_the_stream_round_trips_every_column():
    rows = [
        _node("root", 1_704_067_200_000_000, session="s1"),
        _node("derived", 1_704_067_260_000_000, level="deductive", times_derived=2),
        _node("copy", 1_704_067_320_000_000, observer="scope.team", copied_from="root"),
        _link("derived", 0, "root"),
        _link("derived", 1, "gone"),
        _missing("gone", DELETED),
        _scope("scope.team"),
    ]
    cols = build_graph_columns(rows, LIMIT)
    graph = _decode(encode_graph(cols))

    assert graph["id"] == ["root", "derived", "copy"]
    assert graph["level"] == ["explicit", "deductive", "explicit"]
    assert graph["observer"] == ["alice", "alice", "scope.team"]
    assert graph["observed"] == ["bob", "bob", "bob"]
    assert graph["observer_kind"] == ["peer", "peer", "scope"]
    assert graph["session"] == ["s1", None, None]
    assert [t.timestamp() for t in graph["created_at"]] == [
        1_704_067_200,
        1_704_067_260,
        1_704_067_320,
    ]
    assert graph["times_derived"] == [0, 2, 0]
    assert graph["lineage"] == ["not_applicable", "partial", "not_applicable"]
    assert graph["unresolved_outside"] == [0, 0, 0]
    assert graph["unresolved_deleted"] == [0, 1, 0]
    assert graph["unresolved_unknown"] == [0, 0, 0]
    assert graph["is_copy"] == [False, False, True]
    assert graph["copied_from"] == [None, None, 0]
    assert graph["sources"] == [[], [0], []]


def test_the_stream_has_dictionary_columns_and_a_version():
    body = encode_graph(build_graph_columns([_node("a", 1)], LIMIT))
    schema = read_ipc_stream(body).schema
    for name in ("level", "observer", "observed", "observer_kind", "session"):
        assert DataType.is_dictionary(schema.field(name).type), name
    assert schema.metadata_str == {"honcho.graph.version": graph_arrow.FORMAT_VERSION}
    assert MEDIA_TYPE == "application/vnd.apache.arrow.stream"


def test_the_stream_splits_into_batches_with_a_short_last_one(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(graph_arrow, "BATCH_ROWS", 2)
    rows = [_node(f"n{i}", i) for i in range(5)] + [_link("n4", 0, "n0")]
    body = encode_graph(build_graph_columns(rows, LIMIT))
    assert [batch.num_rows for batch in read_ipc_stream(body)] == [2, 2, 1]
    assert _decode(body)["sources"] == [[], [], [], [], [0]]


def test_a_graph_without_links_encodes():
    # an empty array.array is not aligned for uint32 on Linux; encoding must not use it
    body = encode_graph(build_graph_columns([_node("a", 1), _node("b", 2)], LIMIT))
    assert _decode(body)["sources"] == [[], []]


def test_an_empty_graph_encodes():
    body = encode_graph(GraphColumns(source_offsets=array("i", [0])))
    assert _decode(body)["id"] == []


@pytest.mark.parametrize(
    ("header", "matches"),
    [
        (None, False),
        ('"abc"', True),
        ('W/"abc"', True),
        ('"x", W/"abc"', True),
        ("*", True),
        ('"abcd"', False),
    ],
)
def test_if_none_match_uses_weak_comparison(header: str | None, matches: bool):
    assert etag_matches(header, '"abc"') is matches


def _node_query(
    only: GraphSlice | None = None,
    newest: int | None = None,
    observer: str | None = "alice",
    observed: str | None = "bob",
) -> tuple[str, list[Any]]:
    """The SQL that picks the graph's conclusions, and every bound value."""
    compiled = _graph_statement("w", observer, observed, LIMIT, only, newest).compile(
        dialect=postgresql.dialect()
    )
    sql = " ".join(str(compiled).split())
    return sql[: sql.index(" l AS ")], list(compiled.params.values())


def test_a_plain_graph_reads_one_row_past_the_limit_in_no_order():
    sql, values = _node_query()
    assert "ORDER BY" not in sql
    assert "session_name IN" not in sql
    assert "documents.created_at <" not in sql
    assert "documents.created_at >=" not in sql
    assert LIMIT + 1 in values


def _ordered_read(sql: str) -> tuple[str, str]:
    """The newest query's two levels: the ordered read of documents, and the rest."""
    start = sql.index("FROM (SELECT")
    end = sql.index(") AS recent")
    return sql[start:end], sql[end:]


def _index(name: str) -> Any:
    return next(
        index for index in models.Document.__table__.indexes if index.name == name
    )


def test_newest_reads_documents_in_the_order_of_the_recency_index():
    """The ordered read must match ix_documents_workspace_recent, or Postgres sorts.

    With the liveness filter beside the ORDER BY, Postgres expects an eighth of
    the workspace to pass it and reads and sorts every row. So the liveness
    filter stays outside the ordered read.
    """
    sql, values = _node_query(newest=3, observer=None, observed=None)
    read, rest = _ordered_read(sql)

    index = _index("ix_documents_workspace_recent")
    columns = [column.name for column in index.columns]
    assert columns == ["tenant_id", "workspace_name", "created_at", "id"]
    assert str(index.dialect_options["postgresql"]["where"]) == "deleted_at IS NULL"
    # equality on the index's leading columns, and its predicate
    where = read[read.index(" WHERE ") : read.index(" ORDER BY ")]
    assert where == (
        " WHERE public.documents.tenant_id = %(tenant_id_1)s"
        + " AND public.documents.workspace_name = %(workspace_name_1)s"
        + " AND public.documents.deleted_at IS NULL"
    )
    # then its remaining columns, both descending, and nothing after them
    assert read.endswith(
        " ORDER BY public.documents.created_at DESC, public.documents.id DESC"
        + " LIMIT ALL OFFSET 0"
    )
    # liveness and the cut come after the ordered read
    assert "NOT IN" not in read and "EXISTS" not in read
    assert rest.count("NOT IN") == 3
    assert rest.endswith(
        "ORDER BY recent.created_at DESC, recent.id DESC LIMIT %(param_3)s),"
    )
    assert 3 in values
    assert LIMIT + 1 not in values


def test_newest_of_one_perspective_reads_in_the_order_of_the_collection_index():
    sql, _ = _node_query(newest=3)
    read, rest = _ordered_read(sql)

    columns = [c.name for c in _index("ix_documents_tenant_collection_created").columns]
    assert columns == [
        "tenant_id",
        "observer",
        "observed",
        "workspace_name",
        "created_at",
    ]
    where = read[read.index(" WHERE ") : read.index(" ORDER BY ")]
    for column in columns[:4]:
        assert f"public.documents.{column} = " in where
    assert "NOT IN" not in read and "EXISTS" not in read
    assert (
        " ORDER BY public.documents.created_at DESC, public.documents.id DESC" in read
    )
    assert "recent.session_name NOT IN" in rest


def test_newest_keeps_every_filter_inside_the_ordered_read():
    end = datetime(2024, 2, 1, tzinfo=UTC)
    only = GraphSlice(
        sessions=["s1"], levels=["deductive"], created_before=end, created_after=end
    )
    read, _ = _ordered_read(
        _node_query(only, newest=3, observer=None, observed=None)[0]
    )
    for condition in (
        "public.documents.session_name IN",
        "public.documents.level IN",
        "public.documents.created_at >= ",
        "public.documents.created_at < ",
    ):
        assert condition in read


def test_sessions_narrow_the_conclusions_read():
    sql, values = _node_query(GraphSlice(sessions=["s1", "s2"]))
    assert "public.documents.session_name IN" in sql
    assert ["s1", "s2"] in values


def test_time_bounds_include_the_start_and_leave_out_the_end():
    start = datetime(2024, 1, 1, tzinfo=UTC)
    end = datetime(2024, 2, 1, tzinfo=UTC)
    sql, values = _node_query(GraphSlice(created_after=start, created_before=end))
    assert "public.documents.created_at >= " in sql
    assert "public.documents.created_at < " in sql
    assert "public.documents.created_at <= " not in sql
    assert start in values and end in values

    newest, _ = _node_query(GraphSlice(created_before=end), newest=3)
    assert "public.documents.created_at < " in newest
    assert "ORDER BY public.documents.created_at DESC" in newest


def test_several_perspectives_are_read_as_pairs():
    pairs = [("alice", "bob"), ("carol", "dave")]
    sql, values = _node_query(
        GraphSlice(perspectives=pairs), observer=None, observed=None
    )
    assert sql.count("public.documents.observer = ") == 2
    assert sql.count("public.documents.observed = ") == 2
    assert " OR " in sql
    # a pair is matched whole: alice with dave is not asked for
    assert {"alice", "bob", "carol", "dave"} <= {
        v for v in values if isinstance(v, str)
    }


def test_one_perspective_reads_like_observer_and_observed():
    by_pair, pair_values = _node_query(
        GraphSlice(perspectives=[("alice", "bob"), ("alice", "bob")]),
        observer=None,
        observed=None,
    )
    plain, plain_values = _node_query()
    assert by_pair == plain
    assert pair_values == plain_values


def test_levels_narrow_the_conclusions_read():
    sql, values = _node_query(GraphSlice(levels=["deductive", "inductive"]))
    assert "public.documents.level IN" in sql
    assert ["deductive", "inductive"] in values
    assert "public.documents.level IN" not in _node_query()[0]


def test_days_fold_into_perspectives_in_the_order_given():
    noon = datetime(2024, 1, 3, 12, tzinfo=UTC)
    rows = [
        ("alice", "bob", date(2024, 1, 1), 4, 3, datetime(2024, 1, 1, tzinfo=UTC)),
        ("alice", "bob", date(2024, 1, 3), 2, 0, noon),
        ("alice", "alice", date(2024, 1, 1), 1, 0, datetime(2024, 1, 1, tzinfo=UTC)),
    ]

    bob, me = summarize_days(rows)

    assert (bob.observed, bob.conclusions, bob.derived, bob.newest_at) == (
        "bob",
        6,
        3,
        noon,
    )
    # (day, explicit, derived), and no row for the day with nothing
    assert bob.days == [(date(2024, 1, 1), 1, 3), (date(2024, 1, 3), 2, 0)]
    assert (me.observed, me.conclusions, me.days) == (
        "alice",
        1,
        [(date(2024, 1, 1), 1, 0)],
    )


def test_headers_say_how_many_conclusions_and_from_when():
    us = 1_704_067_200_000_000  # 2024-01-01T00:00:00Z

    assert described(GraphFingerprint(5, 0, 0, 2, us, us + 1)) == {
        "Graph-Conclusions": "2",
        "Graph-Created-First": "2024-01-01T00:00:00+00:00",
        "Graph-Created-Last": "2024-01-01T00:00:00.000001+00:00",
    }
    assert described(GraphFingerprint(0, 0, 0, 0, None, None)) == {
        "Graph-Conclusions": "0"
    }


def test_the_fingerprint_hashes_the_whole_of_every_row_of_the_statement():
    statement = _graph_statement("w", None, None, LIMIT)
    compiled = _with_fingerprint(statement).compile(dialect=postgresql.dialect())
    sql = " ".join(str(compiled).split())

    # the rows are produced once, returned, and hashed
    assert ", g AS MATERIALIZED (" in sql
    rows, fingerprint = sql[sql.index(") SELECT g.kind") :].split(" UNION ALL ")
    assert rows.endswith("FROM g")
    # a row is hashed whole, so a column added to the statement is covered too
    assert "CAST(g AS TEXT) AS row_text FROM g LIMIT ALL OFFSET 0) AS h" in fingerprint
    for seed in (1, 2):
        assert f"sum(hashtextextended(h.row_text, %(hashtextextended_{seed})s))" in (
            fingerprint
        )
    assert [compiled.params[f"hashtextextended_{k}"] for k in (1, 2)] == [0, 1]
    assert fingerprint.count("AS TEXT)") == 7
    # ten columns, like the rows beside it
    assert len(statement.selected_columns) == 10
    assert len(_with_fingerprint(statement).selected_columns) == 10
    assert fingerprint.count("NULL AS ") == 3


def test_the_fingerprint_is_read_from_its_row_among_the_fetched_rows():
    us = 1_704_067_200_000_000
    big = str(2**64 + 5)
    fingerprint = (ROW_FINGERPRINT, "3", big, "-7", "2", str(us), str(us + 9))
    rows = [
        _node("a" * 21, us),
        _node("b" * 21, us + 9),
        _link("b" * 21, 0, "a" * 21),
        (*fingerprint, None, None, None),
    ]

    assert take_fingerprint(rows) == GraphFingerprint(3, 2**64 + 5, -7, 2, us, us + 9)
    # the build takes the same rows and leaves the fingerprint row out
    assert build_graph_columns(rows, LIMIT).ids == ["a" * 21, "b" * 21]

    empty = [(ROW_FINGERPRINT, "0", "0", "0", "0", None, None, None, None, None)]
    assert take_fingerprint(empty) == GraphFingerprint(0, 0, 0, 0, None, None)
    with pytest.raises(ValueError):
        take_fingerprint(rows[:3])


def test_the_etag_changes_with_the_rows_the_request_and_either_version(
    monkeypatch: pytest.MonkeyPatch,
):
    base = GraphFingerprint(3, 10, 20, 2, 1, 2)
    etag = etag_of(base, "[]")
    assert etag == etag_of(GraphFingerprint(3, 10, 20, 2, 1, 2), "[]")
    assert etag.startswith('"') and etag.endswith('"') and len(etag) == 34

    for other in (
        GraphFingerprint(4, 10, 20, 2, 1, 2),
        GraphFingerprint(3, 11, 20, 2, 1, 2),
        GraphFingerprint(3, 10, 21, 2, 1, 2),
    ):
        assert etag_of(other, "[]") != etag
    assert etag_of(base, '["alice"]') != etag

    monkeypatch.setattr(graph_router, "FORMAT_VERSION", "2")
    assert etag_of(base, "[]") != etag
    monkeypatch.undo()
    monkeypatch.setattr(graph_router, "FINGERPRINT_VERSION", "2")
    assert etag_of(base, "[]") != etag


async def _hold(slot: BuildSlot, max_waiting: int, release: asyncio.Event) -> None:
    async with slot.claim(max_waiting):
        await release.wait()


async def _settle() -> None:
    # lets every task started so far run up to its next wait
    for _ in range(5):
        await asyncio.sleep(0)


async def test_a_free_slot_is_taken_without_waiting():
    slot = BuildSlot()
    async with slot.claim(0):
        assert slot.waiting == 0
    # and it is free again, even with no request allowed to wait
    async with slot.claim(0):
        pass


async def test_requests_wait_up_to_the_bound_and_the_next_is_refused():
    slot = BuildSlot()
    release = asyncio.Event()
    building = asyncio.create_task(_hold(slot, 2, release))
    await _settle()
    waiters = [asyncio.create_task(_hold(slot, 2, release)) for _ in range(2)]
    await _settle()
    assert slot.waiting == 2

    with pytest.raises(GraphBusy) as refused:
        async with slot.claim(2):
            pass
    assert refused.value.waiting == 2
    # a refusal neither waits nor takes a place
    assert slot.waiting == 2

    release.set()
    await asyncio.gather(building, *waiters)
    assert slot.waiting == 0
    async with slot.claim(0):
        pass


async def test_a_bound_of_zero_lets_no_request_wait():
    slot = BuildSlot()
    release = asyncio.Event()
    building = asyncio.create_task(_hold(slot, 0, release))
    await _settle()

    with pytest.raises(GraphBusy):
        async with slot.claim(0):
            pass

    release.set()
    await building


async def test_a_cancelled_wait_gives_its_place_back():
    slot = BuildSlot()
    release = asyncio.Event()
    building = asyncio.create_task(_hold(slot, 1, release))
    await _settle()
    gone = asyncio.create_task(_hold(slot, 1, release))
    await _settle()
    assert slot.waiting == 1

    gone.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gone
    assert slot.waiting == 0

    # the place is free for another request, which gets the slot in its turn
    after = asyncio.create_task(_hold(slot, 1, release))
    await _settle()
    assert slot.waiting == 1
    release.set()
    await asyncio.gather(building, after)
    assert slot.waiting == 0


async def test_a_build_that_fails_frees_the_slot():
    slot = BuildSlot()
    with pytest.raises(RuntimeError):
        async with slot.claim(0):
            raise RuntimeError("the build failed")
    async with slot.claim(0):
        pass


def test_retry_after_counts_the_builds_ahead_and_is_capped():
    assert retry_after(0) == 2
    assert retry_after(4) == 10
    assert retry_after(1_000) == RETRY_AFTER_MAX
