"""Fail when a package in the repo has tests that no CI workflow runs.

A package is a directory with a pyproject.toml or package.json (the repo root
is the server, covered by unittest.yml). It has tests when it holds a
``tests/`` or ``__tests__/`` directory, or any ``test_*.py`` / ``*.test.ts``
file. It is covered when one workflow under .github/workflows both filters on a
path glob ``<dir>/**`` for it (or a parent directory) and runs in it: a
``working-directory`` or matrix ``dir`` equal to the package or inside it. A
glob alone doesn't count, since a workflow can list another package's path just
to re-run its own suite when that package changes (``sdks/python/**`` in the
connector workflows). Comment lines are ignored.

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

# `working-directory: <path>` or a matrix `dir: <path>`. A value built from an
# expression (`${{ matrix.example.dir }}`) is skipped; the matrix entry it
# reads is matched on its own line.
RUN_DIR = re.compile(
    r"""(?:working-directory|\bdir):\s*['"]?([A-Za-z0-9_.][^'"\s$]*)"""
)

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


def _workflows() -> list[tuple[set[str], set[str]]]:
    """Each workflow's (path globs, run directories), comment lines left out."""
    out: list[tuple[set[str], set[str]]] = []
    for wf in sorted(WORKFLOWS.glob("*.y*ml")):
        text = "\n".join(
            line
            for line in wf.read_text().splitlines()
            if not line.lstrip().startswith("#")
        )
        out.append((set(PATH_GLOB.findall(text)), set(RUN_DIR.findall(text))))
    return out


def _covered(rel: str, workflows: list[tuple[set[str], set[str]]]) -> bool:
    return any(
        any(rel == g or rel.startswith(g + "/") for g in globs)
        and any(d == rel or d.startswith(rel + "/") for d in dirs)
        for globs, dirs in workflows
    )


def main() -> int:
    workflows = _workflows()
    missing: list[str] = []
    for package in _packages():
        rel = package.relative_to(ROOT).as_posix()
        if rel in EXEMPT or not _has_tests(package):
            continue
        if not _covered(rel, workflows):
            missing.append(rel)
    if missing:
        print("Packages with tests that no workflow under .github/workflows runs:")
        for rel in sorted(missing):
            print(f"  {rel}")
        print(
            "Add a workflow that runs the package's tests and typecheck in its "
            + "directory, filtered on '<dir>/**' (see mcp.yml for a template)."
        )
        return 1
    print("Every package with tests has a CI workflow.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
