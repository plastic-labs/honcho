"""Every revision check in `tests/alembic/revisions` is imported by its package.

A revision's before- and after-upgrade checks register when their module is
imported, and `tests/alembic/revisions/__init__.py` imports them by hand. A
module it doesn't import never runs, and nothing else says so.
"""

import ast
from pathlib import Path

REVISIONS = Path(__file__).parent / "revisions"


def _imported_by_package() -> set[str]:
    tree = ast.parse((REVISIONS / "__init__.py").read_text())
    return {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None
        for alias in node.names
    }


def test_every_revision_check_is_imported() -> None:
    # Read statically: pytest may import these modules itself while collecting.
    modules = {path.stem for path in REVISIONS.glob("test_*.py")}
    missing = sorted(modules - _imported_by_package())
    assert not missing, (
        "Import these in tests/alembic/revisions/__init__.py, or their checks"
        + f" never run: {', '.join(missing)}"
    )
