"""How complete a name is, for the person accepting a suggestion keeps."""

import unicodedata

import pytest

from src.crud.ingest_suggestions import (
    _name_words,  # pyright: ignore[reportPrivateUsage]
)


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("Alex Kim", 2),
        ("Alex", 1),
        ("alex_d", 0),
        ("alexdev", 1),
        ("Mary-Jane O'Brien", 2),
        ("J. R. Tolkien", 3),
        ("Alex Kim (he/him) 🙂", 2),
        ("Alex99", 0),
        ("José García", 2),
        (unicodedata.normalize("NFD", "José García"), 2),
        ("नमस्ते दुनिया", 2),
        ("", 0),
        (None, 0),
    ],
)
def test_name_words(name: str | None, words: int) -> None:
    assert _name_words(name) == words
