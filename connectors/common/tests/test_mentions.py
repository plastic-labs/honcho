"""Mention markup written as names."""

import re

import pytest
from honcho_connector_common.mentions import write_names

MARKUP = re.compile(r"<@(\d+)>")
NAMES = {"1": "@jess", "9": "@ci", "5": "@Ana!"}


@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("Thanks <@1>, ship it", "Thanks @jess, ship it"),
        ("<@1>", "@jess"),
        # A name never runs into a word, or into another name.
        ("hi<@9>now", "hi @ci now"),
        ("<@1><@9>", "@jess @ci"),
        ("<@9>-<@1>", "@ci -@jess"),
        ("<@9>'s turn", "@ci's turn"),
        ("<@5><@9>", "@Ana!@ci"),
        # What nothing names stays as sent.
        ("<@7> and <@1>", "<@7> and @jess"),
        ("no mentions", "no mentions"),
    ],
)
def test_mentions_are_written_as_names(text: str, written: str) -> None:
    assert write_names(text, MARKUP, lambda m: NAMES.get(m.group(1))) == written
