"""`honcho script`: run a Python script that reads Honcho."""

from __future__ import annotations

import contextlib
import io
import sys
import traceback
from pathlib import Path

import typer

from honcho_cli.common import (
    get_resolved_config,
    handle_cmd_flags,
    maybe_refresh_token,
)
from honcho_cli.config import get_client_kwargs
from honcho_cli.experimental import experimental
from honcho_cli.output import print_error
from honcho_cli.script import ReadOnlyHoncho, ScriptError, parallel


@experimental
def script(
    file: str = typer.Argument("-", help="Python file to run, or - for stdin"),
    max_calls: int = typer.Option(
        1000, "--max-calls", min=1, help="Most Honcho requests the script may make"
    ),
    max_chars: int = typer.Option(
        24_000, "--max-chars", min=1, help="Most characters of output to print"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
) -> None:
    """Run a Python script that reads Honcho, and print what it prints.

    The script gets `honcho`, a Honcho SDK client for the workspace that only
    reads, and `parallel(fn, items)`. A peer or session that doesn't exist is an
    error; it is never created. The script is not sandboxed.
    """
    handle_cmd_flags(workspace=workspace)
    config = get_resolved_config()
    if not config.workspace_id:
        print_error(
            "NO_WORKSPACE",
            "No workspace scoped. Pass --workspace/-w or set HONCHO_WORKSPACE_ID.",
        )
        raise typer.Exit(1)
    try:
        source = sys.stdin.read() if file == "-" else Path(file).read_text("utf-8")
    except OSError as e:
        print_error("SCRIPT_NOT_READABLE", f"Can't read {file}: {e.strerror}")
        raise typer.Exit(1) from None

    maybe_refresh_token(config)
    honcho = ReadOnlyHoncho(max_calls=max_calls, **get_client_kwargs(config))
    out = io.StringIO()
    failure: Exception | None = None
    try:
        with contextlib.redirect_stdout(out):
            code = compile(source, file, "exec")
            exec(  # noqa: S102 - running the caller's own script is the command
                code,
                {"__name__": "__main__", "honcho": honcho, "parallel": parallel},
            )
    except Exception as e:
        failure = e

    text = out.getvalue()
    if len(text) > max_chars:
        cut = len(text) - max_chars
        text = f"{text[:max_chars]}\n[{cut:,} more characters cut: print less, or raise --max-chars]\n"
    sys.stdout.write(text)
    if failure is not None:
        line = next(
            (
                f.lineno
                for f in reversed(traceback.extract_tb(failure.__traceback__))
                if f.filename == file
            ),
            getattr(failure, "lineno", None),
        )
        name = "" if isinstance(failure, ScriptError) else f"{type(failure).__name__}: "
        where = f" (line {line})" if line else ""
        print_error("SCRIPT_FAILED", f"{name}{failure}{where}")
        raise typer.Exit(1)
