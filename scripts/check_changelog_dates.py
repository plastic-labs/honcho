#!/usr/bin/env python3
"""
Script that fails when an entry on the docs changelog has no release date, or a
date that differs from the release heading in that component's CHANGELOG.md.

Each <Update> on docs/changelog/introduction.mdx must carry
description="<Month D, YYYY>" (e.g. "December 4, 2026"), the date of the
matching "## [x.y.z] - YYYY-MM-DD" heading. Readers use it to see when a
release shipped.

Note that this script is actively used within CI and our precommit hooks and
should not be removed. If this script is moved, the corresponding workflow job
and precommit hook will need to be updated.
"""

import re
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_CHANGELOG = Path("docs/changelog/introduction.mdx")

# Docs changelog tab title -> the CHANGELOG.md its entries come from.
TAB_SOURCES: dict[str, Path] = {
    "Honcho API": Path("CHANGELOG.md"),
    "Python SDK": Path("sdks/python/CHANGELOG.md"),
    "TypeScript SDK": Path("sdks/typescript/CHANGELOG.md"),
    "Honcho CLI": Path("honcho-cli/CHANGELOG.md"),
}

TAB_RE = re.compile(r'<Tab title="([^"]+)">')
UPDATE_RE = re.compile(r"<Update\b[^>]*>")
LABEL_RE = re.compile(r'label="v([^" ]+)(?: \(Current\))?"')
DESCRIPTION_RE = re.compile(r'description="([^"]*)"')
# Older headings use an em dash between version and date.
HEADING_RE = re.compile(r"^## \[([^\]]+)\] [-—] (\d{4}-\d{2}-\d{2})", re.MULTILINE)


def format_release_date(iso_date: str) -> str:
    """Format YYYY-MM-DD the way the docs changelog shows it, e.g. "December 4, 2026"."""
    d = date.fromisoformat(iso_date)
    return f"{d:%B} {d.day}, {d.year}"


def release_dates(changelog: Path) -> dict[str, str]:
    """Map each version in a CHANGELOG.md to its YYYY-MM-DD release date."""
    return dict(HEADING_RE.findall(changelog.read_text()))


def find_problems(root: Path = PROJECT_ROOT) -> list[str]:
    """Return one message per docs changelog entry whose date is missing or wrong."""
    content = (root / DOCS_CHANGELOG).read_text()
    tabs = list(TAB_RE.finditer(content))
    problems: list[str] = []

    for i, tab in enumerate(tabs):
        title = tab.group(1)
        end = tabs[i + 1].start() if i + 1 < len(tabs) else len(content)
        body = content[tab.end() : end]
        source = TAB_SOURCES.get(title)
        dates = release_dates(root / source) if source else {}

        for update in UPDATE_RE.finditer(body):
            tag = update.group(0)
            label = LABEL_RE.search(tag)
            if label is None:
                problems.append(f'{title}: {tag} has no label="vX.Y.Z"')
                continue
            version = label.group(1)
            where = f"{title} v{version}"

            if source is None:
                problems.append(
                    f'{where}: tab "{title}" has no CHANGELOG.md mapped in '
                    + "scripts/check_changelog_dates.py (TAB_SOURCES)"
                )
                continue
            if version not in dates:
                problems.append(
                    f"{where}: no '## [{version}] - YYYY-MM-DD' heading in {source}"
                )
                continue

            expected = format_release_date(dates[version])
            description = DESCRIPTION_RE.search(tag)
            if description is None:
                problems.append(f'{where}: missing description="{expected}"')
            elif description.group(1) != expected:
                problems.append(
                    f'{where}: description="{description.group(1)}" but {source} '
                    + f'says {dates[version]}, expected description="{expected}"'
                )

    return problems


def main(root: Path = PROJECT_ROOT) -> int:
    problems = find_problems(root)
    if not problems:
        print(f"Every entry on {DOCS_CHANGELOG} has its release date.")
        return 0

    print(
        f"{len(problems)} entr{'y' if len(problems) == 1 else 'ies'} on "
        + f"{DOCS_CHANGELOG} with a missing or wrong release date:",
        file=sys.stderr,
    )
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
