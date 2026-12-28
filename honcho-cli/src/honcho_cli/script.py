"""The client `honcho script` gives a script: reads only, and nothing is created.

The SDK get-or-creates the workspace before its first call, and each peer or
session it is asked for, so a mistyped ID in a script would create an empty one.
``ReadOnlyHoncho`` looks them up instead, and refuses every request that isn't a
known read.

This prevents accidents. It is not a sandbox: a script is ordinary Python with
the caller's own access, as if they had run it themselves.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from honcho import Honcho
from honcho.peer import Peer
from honcho.session import Session

T = TypeVar("T")
R = TypeVar("R")

# The POST routes that only read. Anything else that isn't a GET is refused, so
# a new write route is blocked until someone adds it here.
_READ_POSTS = re.compile(
    r"/workspaces/list$"
    r"|/workspaces/[^/]+/(peers|sessions|scopes|conclusions|dreams)/list$"
    r"|/workspaces/[^/]+/(search|chat|conclusions/query)$"
    r"|/workspaces/[^/]+/peers/[^/]+/(search|chat|representation|sessions)$"
    r"|/workspaces/[^/]+/sessions/[^/]+/(search|messages/list)$"
    r"|/workspaces/[^/]+/scopes/[^/]+/sessions/list$"
)


class ScriptError(Exception):
    """A script asked for something `honcho script` doesn't allow."""


def is_read(method: str, path: str) -> bool:
    """Whether a request only reads."""
    return method == "GET" or (method == "POST" and bool(_READ_POSTS.search(path)))


class ReadOnlyHoncho(Honcho):
    """An SDK client that only reads and never creates what it is asked for."""

    def __init__(self, *, max_calls: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._workspace_ensured = True
        lock = threading.Lock()
        calls = 0

        def guard(send: Callable[..., Any]) -> Callable[..., Any]:
            def guarded(method: str, path: str, *args: Any, **kw: Any) -> Any:
                nonlocal calls
                if not is_read(method.upper(), path):
                    raise ScriptError(
                        f"`honcho script` only reads: {method} {path} was not sent."
                    )
                with lock:
                    calls += 1
                    if calls > max_calls:
                        raise ScriptError(
                            f"The script made more than {max_calls} Honcho calls."
                            + " Narrow it, or raise --max-calls."
                        )
                return send(method, path, *args, **kw)

            return guarded

        http: Any = self._http
        http.request = guard(http.request)
        http.stream = guard(http.stream)

        def no_upload(*_: Any, **__: Any) -> None:
            raise ScriptError("`honcho script` only reads: nothing was uploaded.")

        http.upload = no_upload

    @property
    def aio(self) -> Any:
        raise ScriptError("`honcho script` has no async client. Use parallel().")

    def peer(self, id: str, **changes: Any) -> Peer:  # pyright: ignore
        """The peer with this ID. Raises if there isn't one."""
        self._refuse(changes)
        return self._find(self.peers(filters={"id": id}), "peer", id)

    def session(self, id: str, **changes: Any) -> Session:  # pyright: ignore
        """The session with this ID. Raises if there isn't one."""
        self._refuse(changes)
        return self._find(self.sessions(filters={"id": id}), "session", id)

    @staticmethod
    def _refuse(changes: dict[str, Any]) -> None:
        if changes:
            raise ScriptError(f"`honcho script` only reads: can't set {list(changes)}.")

    def _find(self, matches: Iterable[Any], kind: str, id: str) -> Any:
        for match in matches:
            if match.id == id:
                return match
        raise ScriptError(f"No {kind} {id!r} in workspace {self.workspace_id!r}.")


def parallel(fn: Callable[[T], R], items: Iterable[T], workers: int = 8) -> list[R]:
    """Call ``fn`` on every item at once; results come back in order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))
