"""Mention markup written as names.

The markup and the lookup are each platform's; replacing one with the other is
the same everywhere.
"""

import re
from collections.abc import Callable

_WORD = re.compile(r"\w")


def write_names(
    text: str,
    markup: re.Pattern[str],
    name: Callable[[re.Match[str]], str | None],
) -> str:
    """`text` with each piece of `markup` replaced by what `name` calls it.

    Markup `name` returns None for is left as it was. A name that would run into
    the text beside it gets a space: `hi<@9>` is `hi @ci`, not `hi@ci`, which
    reads as an address and which the bot filter doesn't take as a mention.
    """
    out: list[str] = []
    last = ""  # the last character written
    end = 0
    for match in markup.finditer(text):
        named = name(match)
        if not named:
            continue
        before = text[end : match.start()]
        last = before[-1:] or last
        out.append(before)
        if last == "@" or _WORD.match(last):
            out.append(" ")
        out.append(named)
        last = named[-1]
        end = match.end()
        following = text[end : end + 1]
        if following == "-" or _WORD.match(following):
            out.append(" ")
            last = " "
    out.append(text[end:])
    return "".join(out)
