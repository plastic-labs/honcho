"""Every write to ``documents`` and ``collections`` declares how it locks.

Both tables are written concurrently by the deriver, the dreamer, scope backfill
and removal, the reconciler and the API. A multi-row UPDATE or DELETE locks its
rows in the order its plan scans them, so two writers over overlapping rows can
take them in opposite orders and deadlock (see "Multi-row locking and
deadlocks" in CLAUDE.md). Writers that can overlap lock in a fixed order:
documents in id order, one observer's collections in ``observed`` order.

This test finds every UPDATE and DELETE of the two tables in ``src/`` and fails
until each one is listed in ``EXPECTED_WRITES`` with how it locks, and checks
the listed lock order is visible in its function. A new multi-row writer then
can't land without someone deciding its order.

``unordered`` marks writes that lock in scan order today and have not been shown
safe against an ordered writer. Moving one off that list, by making it lock in
order, is welcome; adding one should come with a reason in the review.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"

MODELS = {"Document": "documents", "Collection": "collections"}

# Each writing function, with how its writes lock and how many it has: a write
# added to a listed function changes the count, so it is decided too.
EXPECTED_WRITES: dict[str, tuple[str, int]] = {
    # collections
    "src/crud/collection.py:update_collection_internal_metadata [collections]": (
        "single_row",
        1,
    ),
    "src/crud/collection.py:merge_collection_internal_metadata_value [collections]": (
        "single_row",
        1,
    ),
    "src/crud/collection.py:merge_observer_collections_internal_metadata_value [collections]": (
        "key_order",
        1,
    ),
    "src/crud/collection.py:record_explicit_documents [collections]": ("key_order", 1),
    "src/crud/workspace.py:delete_workspace [collections]": ("workspace_fence", 1),
    # documents, locked one row or in order
    "src/crud/document.py:soft_delete_session_explicit_documents [documents]": (
        "id_order",
        1,
    ),
    "src/crud/deletion_plan.py:soft_delete_conclusions [documents]": ("id_order", 1),
    "src/crud/document.py:delete_document [documents]": ("single_row", 1),
    "src/reconciler/sync_vectors.py:_bump_document_sync_attempts [documents]": (
        "single_row",
        1,
    ),
    "src/crud/workspace.py:delete_workspace [documents]": ("workspace_fence", 1),
    # documents, locked in scan order
    "src/crud/document.py:_sync_created_documents [documents]": ("unordered", 4),
    "src/crud/document.py:delete_documents [documents]": ("unordered", 1),
    "src/crud/document.py:create_observations [documents]": ("unordered", 4),
    "src/crud/document.py:cleanup_soft_deleted_documents [documents]": ("unordered", 1),
    "src/deriver/scope_backfill.py:_copy_chunk [documents]": ("unordered", 1),
    "src/deriver/scope_backfill.py:_sync_copies_to_vector_store [documents]": (
        "unordered",
        3,
    ),
    "src/deriver/scope_backfill.py:process_scope_removal [documents]": ("unordered", 1),
    "src/reconciler/sync_vectors.py:_sync_documents [documents]": ("unordered", 1),
    "src/reconciler/sync_vectors.py:_cleanup_soft_deleted_documents_pgvector [documents]": (
        "unordered",
        1,
    ),
}

# Text in the writing function that shows its writes lock the listed way. The
# whole function is searched, since a write's predicate is often built above it
# (``.where(*conditions)``).
POLICY_MARKERS: dict[str, re.Pattern[str] | None] = {
    # One row by its primary key or by a collection's unique key.
    "single_row": re.compile(r"\.id == |\bdoc\.id\b|Collection\.observed == observed"),
    # Ids locked in id order first: ``WHERE id IN (SELECT ... ORDER BY id FOR ...)``.
    "id_order": re.compile(
        r"\.order_by\([\w.]*\bid\)\s*\.with_for_update\([\s\S]*\.in_\("
    ),
    # One observer's collections in ``observed`` order, in one statement or a
    # statement per key over sorted keys.
    "key_order": re.compile(
        r"\.order_by\([\w.]*observed[^)]*\)\)?\s*\.with_for_update\(|for key in sorted\("
    ),
    # Workspace deletion: the exclusive ingest fence before any row lock.
    "workspace_fence": re.compile(r"take_workspace_fence\([^)]*exclusive"),
    "unordered": None,
}

RAW_WRITE = re.compile(
    r"\b(UPDATE|DELETE\s+FROM)\s+(\"?\w+\"?\.)?\"?(documents|collections)\"?(\s|$)",
    re.IGNORECASE,
)


def _model_table(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """The table a write targets: ``Document``, ``models.Document``, either's
    ``__table__``, or a local name bound to one (``document = models.Document``)."""
    if isinstance(node, ast.Attribute) and node.attr == "__table__":
        node = node.value
    if isinstance(node, ast.Attribute) and node.attr in MODELS:
        return MODELS[node.attr]
    if isinstance(node, ast.Name):
        return MODELS.get(node.id) or aliases.get(node.id)
    return None


def _written_table(node: ast.Call, aliases: dict[str, str]) -> str | None:
    func = node.func
    name = (
        func.id
        if isinstance(func, ast.Name)
        else func.attr
        if isinstance(func, ast.Attribute)
        else None
    )
    if name in {"update", "delete"}:
        # update(Document), sa.delete(models.Collection), update(document)
        if node.args and (table := _model_table(node.args[0], aliases)):
            return table
        # Document.__table__.update()
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "__table__"
        ):
            return _model_table(func.value, aliases)
    for arg in node.args:
        if (
            isinstance(arg, ast.Constant)
            and isinstance(arg.value, str)
            and (match := RAW_WRITE.search(arg.value))
        ):
            return match.group(3).lower()
    return None


def _writes_in(label: str, source: str) -> dict[str, tuple[str, int]]:
    """Each function that writes a listed table, keyed ``file:function [table]``,
    with the function's source and its number of writes to that table."""
    found: dict[str, tuple[str, int]] = {}

    def visit(
        node: ast.AST,
        function: ast.FunctionDef | ast.AsyncFunctionDef | None,
        aliases: dict[str, str],
    ) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function, aliases = node, dict(aliases)
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and (table := _model_table(node.value, {}))
        ):
            aliases[node.targets[0].id] = table
        if (
            function is not None
            and isinstance(node, ast.Call)
            and (table := _written_table(node, aliases))
        ):
            site = f"{label}:{function.name} [{table}]"
            count = found[site][1] if site in found else 0
            found[site] = (ast.get_source_segment(source, function) or "", count + 1)
        for child in ast.iter_child_nodes(node):
            visit(child, function, aliases)

    visit(ast.parse(source), None, {})
    return found


def _writes() -> dict[str, tuple[str, int]]:
    found: dict[str, tuple[str, int]] = {}
    for path in sorted(SRC.rglob("*.py")):
        found |= _writes_in(str(path.relative_to(SRC.parent)), path.read_text())
    return found


def _unlisted_or_unlocked(
    writes: dict[str, tuple[str, int]], expected: dict[str, tuple[str, int]]
) -> list[str]:
    """Writes that aren't listed, or whose function doesn't show the listed lock."""
    problems = [f"{site}: not listed" for site in writes if site not in expected]
    problems += [
        f"{site}: listed but writes nothing" for site in expected if site not in writes
    ]
    for site, (function_source, count) in writes.items():
        if site not in expected:
            continue
        policy, listed_count = expected[site]
        if count != listed_count:
            problems.append(f"{site}: has {count} writes, listed with {listed_count}")
        marker = POLICY_MARKERS[policy]
        if marker is not None and marker.search(function_source) is None:
            problems.append(f"{site}: does not lock as {policy}")
    return problems


def test_every_document_and_collection_write_has_a_lock_policy() -> None:
    problems = _unlisted_or_unlocked(_writes(), EXPECTED_WRITES)
    assert problems == [], (
        "Every UPDATE or DELETE of documents or collections must be listed in "
        + "EXPECTED_WRITES, and lock the listed way: "
        + "\n".join(problems)
    )


@pytest.mark.parametrize(
    "write",
    [
        "await db.execute(sa.update(models.Document).values(content='x'))",
        "await db.execute(delete(Collection).where(y))",
        "await db.execute(models.Document.__table__.delete())",
        'await db.execute(text("DELETE FROM documents WHERE x"))',
        'await db.execute(text("UPDATE public.collections SET x = 1"))',
        "document = models.Document\n    await db.execute(update(document))",
    ],
    ids=[
        "module-update",
        "bare-delete",
        "table-delete",
        "raw-delete",
        "raw-schema-update",
        "aliased-update",
    ],
)
def test_the_guard_finds_each_form_of_write(write: str) -> None:
    source = f"async def writer(db):\n    {write}\n"
    writes = _writes_in("m.py", source)
    assert len(writes) == 1
    [site] = writes
    assert _unlisted_or_unlocked(writes, {}) == [f"{site}: not listed"]


def test_the_guard_checks_the_listed_lock() -> None:
    ordered = (
        "async def writer(db):\n"
        "    locked = select(Document.id).where(x).order_by(Document.id)"
        ".with_for_update(key_share=True)\n"
        "    await db.execute(update(Document).where(Document.id.in_(locked)))\n"
    )
    unordered = (
        "async def writer(db):\n    await db.execute(update(Document).where(x))\n"
    )
    expected = {"m.py:writer [documents]": ("id_order", 1)}
    assert _unlisted_or_unlocked(_writes_in("m.py", ordered), expected) == []
    assert _unlisted_or_unlocked(_writes_in("m.py", unordered), expected) == [
        "m.py:writer [documents]: does not lock as id_order"
    ]
    second_write = ordered + "    await db.execute(update(Document).where(y))\n"
    assert _unlisted_or_unlocked(_writes_in("m.py", second_write), expected) == [
        "m.py:writer [documents]: has 2 writes, listed with 1"
    ]
