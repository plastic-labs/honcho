"""Attached files as records: which are read, how they're split, what fails."""

import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from honcho_connector_common.files import (
    MAX_CONTENT,
    MAX_FILE_BYTES,
    FileUnavailable,
    SentFiles,
    SharedFile,
    download,
    read_files,
    split_lines,
    text_kind,
)

MESSAGE: dict[str, Any] = {
    "source": "chat",
    "source_instance": "T1",
    "source_id": "m1",
    "created_at": "2026-11-04T10:00:00+00:00",
    "revised_at": "2026-11-04T10:05:00+00:00",
    "container": {"id": "c1", "name": "dev"},
    "author": {"id": "1", "name": "jess"},
    "participants": [{"id": "2", "name": "maya"}],
    "content": "Notes attached\n[attachment: notes.md]",
    "metadata": {"url": "https://chat.example/m1", "reply_to": "m0", "thread": "m0"},
}


def shared(
    name: str = "notes.md",
    *,
    source_id: str = "m1:file:f1",
    url: str | None = "https://f.example",
    size: int | None = None,
    content_type: str | None = None,
) -> SharedFile:
    return SharedFile(source_id, name, url, size, content_type)


def test_a_text_file_is_a_record_beside_its_message() -> None:
    found = read_files(MESSAGE, [shared()], lambda _url: b"\xef\xbb\xbf# Notes\nShip")

    assert found == {
        "m1:file:f1": [
            {
                "source": "chat",
                "source_instance": "T1",
                "source_id": "m1:file:f1",
                "created_at": MESSAGE["created_at"],
                # The file didn't change when its message was edited.
                "revised_at": None,
                "container": MESSAGE["container"],
                "author": MESSAGE["author"],
                "participants": [],
                "content": "[attachment: notes.md]\n# Notes\nShip",
                "metadata": {
                    "attachment_name": "notes.md",
                    "attachment_type": "markdown",
                    "attachment_of": "m1",
                    "url": "https://chat.example/m1",
                    "thread": "m0",
                },
            }
        ]
    }


def test_a_long_file_is_split_at_line_ends_without_losing_text() -> None:
    text = "".join(f"line {n}\n" for n in range(6_000))
    records = read_files(MESSAGE, [shared()], lambda _url: text.encode())["m1:file:f1"]

    count = len(records)
    assert count == 3
    assert [r["source_id"] for r in records] == [
        f"m1:file:f1:{n:03d}" for n in range(1, count + 1)
    ]
    assert all(len(r["content"]) <= MAX_CONTENT for r in records)
    assert records[1]["metadata"]["part"] == 2
    assert records[1]["metadata"]["parts"] == count
    headers, bodies = zip(*(r["content"].split("\n", 1) for r in records), strict=True)
    assert headers[0] == f"[attachment: notes.md] (part 1 of {count})"
    assert "".join(bodies) == text


def test_a_line_over_the_limit_is_cut() -> None:
    assert split_lines("abcdefgh\nij", 3) == ["abc", "def", "gh\n", "ij"]
    assert split_lines("ab\ncd", 3) == ["ab\n", "cd"]
    assert split_lines("abc", 3) == ["abc"]


@pytest.mark.parametrize(
    ("name", "content_type", "kind"),
    [
        ("Notes.MD", None, "markdown"),
        ("message.txt", "text/plain; charset=utf-8", "text"),
        ("Untitled", "text/plain", "text"),
        ("Untitled", None, None),
        ("data.csv", "text/csv", None),
        # Slack calls code plain text; its extension says what it is.
        ("deploy.py", "text/plain", None),
        ("trace.png", "image/png", None),
    ],
)
def test_only_markdown_and_plain_text_are_read(
    name: str, content_type: str | None, kind: str | None
) -> None:
    assert text_kind(shared(name, content_type=content_type)) == kind


def _refuse(_url: str) -> bytes:
    raise FileUnavailable("HTTP 403")


def _unread(_url: str) -> bytes:
    raise AssertionError("downloaded")


def _bytes(body: bytes) -> Callable[[str], bytes]:
    return lambda _url: body


@pytest.mark.parametrize(
    ("file", "read", "why"),
    [
        (shared(size=MAX_FILE_BYTES + 1), _unread, "over the size limit"),
        (shared(url=None), _unread, "no download link"),
        (shared(), _refuse, "HTTP 403"),
        (shared(), _bytes(b"PK\x00\x01"), "UTF-8"),
        (shared(), _bytes(b"caf\xe9"), "UTF-8"),
        (shared(), _bytes(b" \n"), "empty"),
    ],
)
def test_a_file_that_cant_be_kept_is_logged_and_left_out(
    file: SharedFile,
    read: Callable[[str], bytes],
    why: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def reading(url: str) -> bytes:
        return b"kept" if url == "https://good.example" else read(url)

    good = shared(source_id="m1:file:f2", url="https://good.example")
    with caplog.at_level(logging.WARNING):
        found = read_files(MESSAGE, [file, good], reading)

    assert list(found) == ["m1:file:f2"]
    assert why in caplog.text


def _http(*answers: httpx.Response | Exception) -> httpx.Client:
    waiting = list(answers)

    def handle(_request: httpx.Request) -> httpx.Response:
        answer = waiting.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_a_download_waits_out_what_may_pass() -> None:
    waits: list[float] = []
    http = _http(
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.ConnectError("secret-url"),
        httpx.Response(200, content=b"text"),
    )

    assert download(http, "https://f.example/x", sleep=waits.append).content == b"text"
    assert waits == [7.0, 4.0]


@pytest.mark.parametrize(
    ("answers", "why"),
    [
        ([httpx.Response(404)], "HTTP 404"),
        # Never followed: the client may be sending a token.
        ([httpx.Response(302, headers={"Location": "https://x.example"})], "HTTP 302"),
        ([httpx.Response(500)] * 3, "HTTP 500"),
        ([httpx.ConnectError("https://signed.example/?sig=1")] * 3, "ConnectError"),
        ([httpx.Response(200, content=b"x" * (MAX_FILE_BYTES + 1))], "size limit"),
    ],
)
def test_a_download_that_fails_says_why_without_the_link(
    answers: list[httpx.Response | Exception], why: str
) -> None:
    with pytest.raises(FileUnavailable) as caught:
        download(_http(*answers), "https://f.example/x", sleep=lambda _s: None)

    assert why in str(caught.value)
    assert "sig=1" not in str(caught.value)


def test_sent_files_are_found_again_by_their_message() -> None:
    sent = SentFiles(size=2)
    one, two = shared(), shared(source_id="m1:file:f2")
    sent.add("m1", read_files(MESSAGE, [one, two], lambda _url: b"text"))

    assert sent.unsent("m1", [one, two]) == []
    assert sent.unsent("m2", [one]) == [one]
    # An edit took one off; the other goes when the message does.
    assert sent.drop("m1", keep={"m1:file:f2"}) == ["m1:file:f1"]
    assert sent.drop("m1") == ["m1:file:f2"]
    assert sent.drop("m1") == []


def test_sent_files_forgets_the_oldest_messages() -> None:
    sent = SentFiles(size=2)
    for n in range(3):
        sent.add(f"m{n}", {f"f{n}": [{"source_id": f"f{n}"}]})

    assert [sent.drop(f"m{n}") for n in range(3)] == [[], ["f1"], ["f2"]]
