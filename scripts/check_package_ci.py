"""Fail when a package in the repo has tests that no CI workflow runs.

A package is a directory with a pyproject.toml or package.json (the repo root
is the server, covered by unittest.yml). It has tests when it holds a
``tests/`` or ``__tests__/`` directory, or any ``test_*.py`` / ``*.test.ts``
file. It is covered when some workflow under .github/workflows names a path
glob ``<dir>/**`` for it or a parent directory: the per-package workflows
filter on that glob and run the package's suite.

Standard library only, so CI runs it without installing the project.

    python scripts/check_package_ci.py
"""

import re
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
MANIFESTS = ("pyproject.toml", "package.json")
SKIP_DIRS = {"node_modules", ".venv", ".git", "dist", "build"}

# A package whose tests run somewhere this check can't see, with the reason.
EXEMPT: dict[str, str] = {}

# '<path>/**' in a workflow, quoted or not. A glob starting with '*' matches
# by extension, not by package, so it doesn't count.
PATH_GLOB = re.compile(r"""['"]?([A-Za-z0-9_.][^'"\s*]*)/\*\*['"]?""")


def _walk(path: Path) -> Iterator[Path]:
    for child in path.iterdir():
        if child.is_dir():
            if child.name in SKIP_DIRS:
                continue
            yield child
            yield from _walk(child)


def _packages() -> list[Path]:
    dirs = [ROOT, *_walk(ROOT)]
    return [d for d in dirs if d != ROOT and any((d / m).is_file() for m in MANIFESTS)]


def _has_tests(package: Path) -> bool:
    for d in [package, *_walk(package)]:
        if d.name in ("tests", "__tests__"):
            return True
        for f in d.iterdir():
            if f.is_file() and (
                (f.name.startswith("test_") and f.suffix == ".py")
                or f.name.endswith((".test.ts", ".test.tsx", ".test.js"))
            ):
                return True
    return False


def _covered_globs() -> set[str]:
    globs: set[str] = set()
    for wf in WORKFLOWS.glob("*.y*ml"):
        globs.update(PATH_GLOB.findall(wf.read_text()))
    return globs


def main() -> int:
    globs = _covered_globs()
    missing: list[str] = []
    for package in _packages():
        rel = package.relative_to(ROOT).as_posix()
        if rel in EXEMPT or not _has_tests(package):
            continue
        if not any(rel == g or rel.startswith(g + "/") for g in globs):
            missing.append(rel)
    if missing:
        print("Packages with tests that no workflow under .github/workflows runs:")
        for rel in sorted(missing):
            print(f"  {rel}")
        print(
            "Add a workflow that runs the package's tests and typecheck, "
            + "filtered on '<dir>/**' (see mcp.yml for a template)."
        )
        return 1
    print("Every package with tests has a CI workflow.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
