"""The text of files attached to messages, as ingest records of their own.

A connector lists a message's files (`SharedFile`) and says how to download one;
`read_files` does the rest. A file that can't be kept never stops its message:
the message already has a note naming it.
"""

import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, final

import httpx

logger = logging.getLogger(__name__)

# The ingest API's limit on one record's content.
MAX_CONTENT = 25_000
MAX_FILE_BYTES = 1024 * 1024
# Room in a record for the line that says which file, and which part, it is.
_HEADER_ROOM = 700

# The files whose text is kept, by extension, and what each is recorded as.
TEXT_FILES: Mapping[str, str] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
}
# The same, for a file whose name has no extension.
TEXT_TYPES: Mapping[str, str] = {"text/markdown": "markdown", "text/plain": "text"}

_ATTEMPTS = 3
_MAX_WAIT = 30.0

Record = dict[str, Any]


@dataclass(frozen=True)
class SharedFile:
    """A file attached to a message, as its platform describes it."""

    source_id: str
    """Its record's ID: the message's, then the platform's ID for the file."""
    name: str
    url: str | None
    size: int | None = None
    content_type: str | None = None


class FileUnavailable(Exception):
    """A file couldn't be downloaded. The reason never holds its URL, which can
    be a signed one."""


def text_kind(file: SharedFile) -> str | None:
    """`markdown` or `text` for a file whose text is kept, else None."""
    extension = PurePosixPath(file.name).suffix.lower()
    if extension:
        return TEXT_FILES.get(extension)
    media_type = (file.content_type or "").partition(";")[0].strip().lower()
    return TEXT_TYPES.get(media_type)


def download(
    http: httpx.Client, url: str, *, sleep: Callable[[float], None] = time.sleep
) -> httpx.Response:
    """GET a file of at most `MAX_FILE_BYTES`, retrying what may pass.

    Redirects aren't followed: the client may be sending a token.

    Raises:
        FileUnavailable: it was refused, kept failing, or is over the limit.
    """
    reason = "no answer"
    for attempt in range(1, _ATTEMPTS + 1):
        wait = 2.0**attempt
        try:
            with http.stream("GET", url) as response:
                if response.status_code == 200:
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body += chunk
                        if len(body) > MAX_FILE_BYTES:
                            raise FileUnavailable("over the size limit")
                    return httpx.Response(
                        200,
                        headers={
                            "Content-Type": response.headers.get("Content-Type", "")
                        },
                        content=bytes(body),
                    )
                reason = f"HTTP {response.status_code}"
                if response.status_code != 429 and response.status_code < 500:
                    raise FileUnavailable(reason)
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    wait = float(retry_after)
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            # The exception's text can include the URL and request headers.
            reason = type(error).__name__
        if attempt < _ATTEMPTS:
            sleep(min(wait, _MAX_WAIT))
    raise FileUnavailable(reason)


def _decode(body: bytes) -> str | None:
    """The bytes as text, or None when they aren't UTF-8 text."""
    if b"\x00" in body:
        return None
    try:
        return body.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None


def split_lines(text: str, limit: int) -> list[str]:
    """Text cut into parts of at most `limit` characters, after a line end where
    there is one. Joined, the parts are the text."""
    parts: list[str] = []
    start = 0
    while len(text) - start > limit:
        cut = text.rfind("\n", start, start + limit) + 1
        if cut <= start:
            cut = start + limit
        parts.append(text[start:cut])
        start = cut
    parts.append(text[start:])
    return parts


def _records(
    message: Mapping[str, Any], file: SharedFile, kind: str, text: str
) -> list[Record]:
    metadata: dict[str, Any] = {
        "attachment_name": file.name,
        "attachment_type": kind,
        "attachment_of": message["source_id"],
    }
    # The link is the message's: a file has no lasting one of its own. A thread's
    # file is part of the thread's conversation.
    for key in ("url", "thread"):
        if key in message["metadata"]:
            metadata[key] = message["metadata"][key]
    header = f"[attachment: {file.name}]"
    whole = f"{header}\n{text}"
    if len(whole) <= MAX_CONTENT:
        parts = [whole]
    else:
        cut = split_lines(text, MAX_CONTENT - _HEADER_ROOM)
        # A part of blank lines alone says nothing.
        cut = [part for part in cut if part.strip()]
        parts = [
            f"{header} (part {n} of {len(cut)})\n{part}"
            for n, part in enumerate(cut, start=1)
        ]
    many = len(parts) > 1
    return [
        {
            "source": message["source"],
            "source_instance": message["source_instance"],
            "source_id": file.source_id + (f":{n:03d}" if many else ""),
            "created_at": message["created_at"],
            "revised_at": None,
            "container": message["container"],
            "author": message["author"],
            "participants": [],
            "content": part,
            "metadata": {
                **metadata,
                **({"part": n, "parts": len(parts)} if many else {}),
            },
        }
        for n, part in enumerate(parts, start=1)
    ]


def read_files(
    message: Mapping[str, Any],
    files: Iterable[SharedFile],
    read: Callable[[str], bytes],
) -> dict[str, list[Record]]:
    """The records of a message's text files, by each file's `source_id`.

    `message` is the message's own record, and `read` downloads a URL, raising
    `FileUnavailable` when it can't. A file that isn't kept is logged and left out.
    """
    found: dict[str, list[Record]] = {}
    for file in files:
        kind = text_kind(file)
        if kind is None:
            logger.debug("Keeping only the name of %s: not a text file", file.source_id)
            continue
        if file.size is not None and file.size > MAX_FILE_BYTES:
            problem = "over the size limit"
        elif not file.url:
            problem = "it has no download link"
        else:
            try:
                text = _decode(read(file.url))
            except FileUnavailable as error:
                problem = str(error)
            else:
                if text is not None and text.strip():
                    found[file.source_id] = _records(message, file, kind, text)
                    continue
                problem = "it is empty" if text is not None else "it isn't UTF-8 text"
        logger.warning("Keeping only the name of file %s: %s", file.source_id, problem)
    return found


@final
class SentFiles:
    """Which file records a follower sent with which message.

    A delete, or an edit that takes a file off, names only the message; this is
    how its files' records are found. It covers this run's latest `size`
    messages with files, not those an earlier run sent.
    """

    def __init__(self, size: int = 10_000) -> None:
        self._size = size
        self._sent: OrderedDict[str, dict[str, list[str]]] = OrderedDict()

    def add(self, message_id: str, files: Mapping[str, list[Record]]) -> None:
        if not files:
            return
        sent = self._sent.setdefault(message_id, {})
        for file_id, records in files.items():
            sent[file_id] = [str(r["source_id"]) for r in records]
        self._sent.move_to_end(message_id)
        while len(self._sent) > self._size:
            self._sent.popitem(last=False)

    def unsent(self, message_id: str, files: Iterable[SharedFile]) -> list[SharedFile]:
        """The files that haven't been sent with this message."""
        sent = self._sent.get(message_id, {})
        return [f for f in files if f.source_id not in sent]

    def drop(self, message_id: str, *, keep: Collection[str] = ()) -> list[str]:
        """Forget the message's files but `keep`; their records' IDs, to delete."""
        sent = self._sent.get(message_id, {})
        gone = [file_id for file_id in sent if file_id not in keep]
        dropped = [record_id for file_id in gone for record_id in sent.pop(file_id)]
        if not sent:
            self._sent.pop(message_id, None)
        return dropped
