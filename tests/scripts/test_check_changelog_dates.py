"""Tests for the check_changelog_dates script."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_changelog_dates import (
    PROJECT_ROOT,
    find_problems,
    format_release_date,
    main,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _docs(api_updates: str, cli_updates: str = "") -> str:
    return (
        "<Tabs>\n"
        + '    <Tab title="Honcho API">\n'
        + api_updates
        + "    </Tab>\n"
        + '    <Tab title="Honcho CLI">\n'
        + cli_updates
        + "    </Tab>\n"
        + "</Tabs>\n"
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    _write(
        tmp_path / "CHANGELOG.md",
        "# Changelog\n\n## [3.8.0] - 2026-12-04\n\n## [2.3.3] — 2025-10-01\n",
    )
    _write(tmp_path / "honcho-cli/CHANGELOG.md", "## [0.7.0] - 2026-12-04\n")
    _write(
        tmp_path / "docs/changelog/introduction.mdx",
        _docs(
            '        <Update label="v3.8.0 (Current)" description="December 4, 2026">\n'
            + '        <Update label="v2.3.3" description="October 1, 2025">\n',
            '        <Update label="v0.7.0 (Current)" description="December 4, 2026">\n',
        ),
    )
    return tmp_path


def test_format_release_date() -> None:
    assert format_release_date("2026-12-04") == "December 4, 2026"
    assert format_release_date("2025-10-01") == "October 1, 2025"


def test_dated_entries_pass(root: Path) -> None:
    assert find_problems(root) == []
    assert main(root) == 0


def test_missing_description_fails(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(
        root / "docs/changelog/introduction.mdx",
        _docs('        <Update label="v3.8.0 (Current)">\n'),
    )
    assert main(root) == 1
    err = capsys.readouterr().err
    assert "Honcho API v3.8.0" in err
    assert 'missing description="December 4, 2026"' in err


def test_wrong_date_fails(root: Path) -> None:
    _write(
        root / "docs/changelog/introduction.mdx",
        _docs('        <Update label="v3.8.0" description="December 3, 2026">\n'),
    )
    [problem] = find_problems(root)
    assert "says 2026-12-04" in problem


def test_version_missing_from_changelog_fails(root: Path) -> None:
    _write(
        root / "docs/changelog/introduction.mdx",
        _docs(
            "",
            '        <Update label="v0.8.0" description="December 5, 2026">\n',
        ),
    )
    [problem] = find_problems(root)
    assert "Honcho CLI v0.8.0" in problem
    assert "honcho-cli/CHANGELOG.md" in problem


def test_unmapped_tab_fails(root: Path) -> None:
    _write(
        root / "docs/changelog/introduction.mdx",
        '<Tab title="Go SDK">\n        <Update label="v0.1.0" description="x">\n</Tab>\n',
    )
    [problem] = find_problems(root)
    assert 'tab "Go SDK"' in problem


def test_repository_changelog_is_dated() -> None:
    assert find_problems(PROJECT_ROOT) == []
