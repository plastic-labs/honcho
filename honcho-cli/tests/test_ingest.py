"""`honcho ingest` and the exclusions: import, status, derive, exclude/include."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import Result
from honcho import ConflictError, NotFoundError
from honcho.api_types import (
    IngestAccount,
    IngestDeriveResponse,
    IngestEstimatePace,
    IngestEstimateResponse,
    IngestEstimateSource,
    IngestEstimateTotal,
    IngestEstimateTotalPace,
    IngestEstimateTotals,
    IngestPeer,
    IngestRecordCounts,
    IngestRecordResult,
    IngestResponse,
    IngestSession,
    IngestSourceDryRun,
    IngestStatusResponse,
    IngestSuggestion,
    IngestSuggestionAccepted,
    IngestSuggestionCounts,
    IngestSuggestionSession,
    IngestSuggestionStageCounts,
    PeerConfig,
    QueueStatusResponse,
    SessionConfiguration,
)
from honcho_cli.main import app
from typer.testing import CliRunner

BASE_URL = "http://localhost:8000"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    f = tmp_path / "config.json"
    monkeypatch.setattr("honcho_cli.config.CONFIG_DIR", tmp_path)
    monkeypatch.setattr("honcho_cli.config.CONFIG_FILE", f)
    for k in [k for k in os.environ if k.startswith("HONCHO_")]:
        monkeypatch.delenv(k)
    # These commands are experimental: on here, off in the tests that check that.
    monkeypatch.setenv("HONCHO_EXPERIMENTAL", "1")
    f.write_text(json.dumps({"apiKey": "k", "environmentUrl": BASE_URL}))
    return f


@pytest.fixture
def runner():
    return CliRunner()


def _record(n: int) -> dict[str, Any]:
    return {
        "source": "discord",
        "source_instance": "g1",
        "source_id": f"m{n}",
        "created_at": "2026-11-04T10:00:00Z",
        "container": {"id": "c1", "name": "dev"},
        "author": {"id": f"u{n % 2}", "name": f"Person {n % 2}"},
        "content": f"message {n}",
    }


def _jsonl(tmp_path: Path, records: list[dict[str, Any]], *, extra: str = "") -> Path:
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + extra)
    return path


def _ingest_response(count: int, offset: int = 0) -> IngestResponse:
    return IngestResponse(
        records=[
            IngestRecordResult(
                index=offset + i,
                outcome="created",
                session_id="dev-1",
                peer_id=f"person-{(offset + i) % 2}",
                derivation="deferred",
            )
            for i in range(count)
        ]
    )


def _client(*, api_key: str = "k", **methods) -> MagicMock:
    client = MagicMock()
    client.base_url = BASE_URL
    client._http.api_key = api_key
    for name, value in methods.items():
        setattr(client, name, value)
    return client


def _config(workspace: str = "ws1") -> MagicMock:
    return MagicMock(workspace_id=workspace, peer_id="", session_id="")


def _api_error(cls, _status: int):
    return cls("nope")


# --- import -------------------------------------------------------------------


def test_import_sends_the_file_deferred_and_summarizes(cfg, runner, tmp_path):
    ingest = MagicMock(side_effect=lambda chunk, derive: _ingest_response(len(chunk)))
    path = _jsonl(tmp_path, [_record(n) for n in range(3)], extra="\n")
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_client(ingest=ingest), _config()),
    ):
        result = runner.invoke(app, ["ingest", "import", str(path), "-w", "ws1"])

    assert result.exit_code == 0, result.stderr
    [(chunk,), kwargs] = ingest.call_args
    assert kwargs == {"derive": "later"}
    assert [r.source_id for r in chunk] == ["m0", "m1", "m2"]
    summary = json.loads(result.stdout)
    assert summary == {
        "workspace": "ws1",
        "records": 3,
        "created": 3,
        "updated": 0,
        "deleted": 0,
        "duplicate": 0,
        "rejected": 0,
        "rejected_reasons": {},
        "bot_records_held_back": 0,
        "sessions": 1,
        "authors": 2,
        "derive": "later",
    }


def _bot_thread() -> list[dict[str, Any]]:
    bot = {"id": "b1", "name": "ci", "bot": True}
    return [
        _record(0),
        {**_record(1), "author": bot},  # nobody answers this one
        {**_record(2), "author": bot},
        {**_record(3), "metadata": {"reply_to": "m2"}},  # a person replies to m2
    ]


def test_import_holds_back_bot_records_no_one_interacted_with(cfg, runner, tmp_path):
    ingest = MagicMock(side_effect=lambda chunk, derive: _ingest_response(len(chunk)))
    path = _jsonl(tmp_path, _bot_thread())
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_client(ingest=ingest), _config()),
    ):
        result = runner.invoke(app, ["ingest", "import", str(path)])

    assert result.exit_code == 0, result.stderr
    [(chunk,), _] = ingest.call_args
    assert [r.source_id for r in chunk] == ["m0", "m2", "m3"]
    summary = json.loads(result.stdout)
    assert summary["records"] == 3
    assert summary["bot_records_held_back"] == 1


@pytest.mark.parametrize(("bots", "sent"), [("all", 4), ("none", 2)])
def test_import_bots_all_or_none(cfg, runner, tmp_path, bots, sent):
    ingest = MagicMock(side_effect=lambda chunk, derive: _ingest_response(len(chunk)))
    path = _jsonl(tmp_path, _bot_thread())
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_client(ingest=ingest), _config()),
    ):
        result = runner.invoke(app, ["ingest", "import", str(path), "--bots", bots])

    assert result.exit_code == 0, result.stderr
    assert len(ingest.call_args.args[0]) == sent


def test_import_refuses_an_unknown_bots_choice(cfg, runner, tmp_path):
    path = _jsonl(tmp_path, [_record(0)])
    result = runner.invoke(app, ["ingest", "import", str(path), "--bots", "some"])

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "INVALID_ARGUMENT"


def test_import_reads_a_large_file_in_chunks(cfg, runner, tmp_path):
    ingest = MagicMock(side_effect=lambda chunk, derive: _ingest_response(len(chunk)))
    path = _jsonl(tmp_path, [_record(n) for n in range(2500)])
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_client(ingest=ingest), _config()),
    ):
        result = runner.invoke(app, ["ingest", "import", str(path), "--derive", "now"])

    assert result.exit_code == 0, result.stderr
    assert [len(call.args[0]) for call in ingest.call_args_list] == [1000, 1000, 500]
    assert {call.kwargs["derive"] for call in ingest.call_args_list} == {"now"}
    assert json.loads(result.stdout)["records"] == 2500


def test_a_bad_line_stops_the_import_with_its_line_number(cfg, runner, tmp_path):
    bad = _record(2)
    del bad["created_at"]
    ingest = MagicMock()
    path = _jsonl(tmp_path, [_record(0), _record(1), bad])
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_client(ingest=ingest), _config()),
    ):
        result = runner.invoke(app, ["ingest", "import", str(path)])

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "INVALID_RECORD"
    assert error["details"] == {"line": 3}
    ingest.assert_not_called()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (_api_error(NotFoundError, 404), "WORKSPACE_NOT_FOUND"),
        (_api_error(ConflictError, 409), "NOT_AUTO_WORKSPACE"),
    ],
)
def test_import_explains_a_missing_or_regular_workspace(
    cfg, runner, tmp_path, error, code
):
    path = _jsonl(tmp_path, [_record(0)])
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_client(ingest=MagicMock(side_effect=error)), _config()),
    ):
        result = runner.invoke(app, ["ingest", "import", str(path)])

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == code


def test_an_unknown_derive_mode_is_refused(cfg, runner, tmp_path):
    path = _jsonl(tmp_path, [_record(0)])
    result = runner.invoke(app, ["ingest", "import", str(path), "--derive", "soon"])
    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "INVALID_ARGUMENT"


# --- status and exclusions ------------------------------------------------------


def _person(peer_id: str, name: str, messages: int, modeled: bool = True) -> IngestPeer:
    return IngestPeer(
        peer_id=peer_id,
        display_name=name,
        accounts=[
            IngestAccount(
                source="discord", source_instance="g1", id=peer_id, display_name=name
            )
        ],
        messages=messages,
        modeled=modeled,
    )


PEOPLE = [
    _person("jess-1", "Jessica", 30),
    _person("alex-1", "Alex", 20),
    _person("alex-2", "alex", 5),
    _person("stats-1", "Usage Stats", 3),
]
SESSIONS = [
    IngestSession(
        session_id="dev-1",
        display_name="#dev",
        source="discord",
        source_instance="g1",
        messages=40,
        modeled=True,
    ),
    IngestSession(
        session_id="random-1",
        display_name="#random",
        source="discord",
        source_instance="g1",
        messages=18,
        modeled=True,
    ),
]
STATUS = IngestStatusResponse(
    records=IngestRecordCounts(deferred=58, pending=0, queued=0),
    deferred_tokens=1234,
    peers=4,
    peers_not_modeled=0,
    sessions=2,
    sessions_not_modeled=0,
)


def _review_client(**extra) -> MagicMock:
    methods = {
        "ingest_status": MagicMock(return_value=STATUS),
        "ingest_peers": MagicMock(return_value=iter(PEOPLE)),
        "ingest_sessions": MagicMock(return_value=iter(SESSIONS)),
        "ingest_estimate": MagicMock(return_value=ESTIMATE),
    }
    return _client(**{**methods, **extra})


def _status(runner: CliRunner, client: MagicMock) -> Result:
    with patch(
        "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
    ):
        return runner.invoke(app, ["ingest", "status", "-w", "ws1"])


def test_status_lists_people_and_sessions(cfg, runner):
    result = _status(runner, _review_client())

    assert result.exit_code == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["status"]["records"]["deferred"] == 58
    assert [p["peer_id"] for p in out["peers"]] == [
        "jess-1",
        "alex-1",
        "alex-2",
        "stats-1",
    ]
    assert [s["display_name"] for s in out["sessions"]] == ["#dev", "#random"]


def _exclude(
    runner, command: list[str], client: MagicMock, peer_cls=None, session_cls=None
):
    patches: list[Any] = [
        patch("honcho_cli.commands.ingest.get_client", return_value=(client, _config()))
    ]
    if peer_cls is not None:
        patches.append(patch("honcho_cli.commands.ingest.Peer", peer_cls))
    if session_cls is not None:
        patches.append(patch("honcho_cli.commands.ingest.Session", session_cls))
    for p in patches:
        p.start()
    try:
        return runner.invoke(app, [*command, "-w", "ws1"])
    finally:
        for p in patches:
            p.stop()


def _peer_cls(current: PeerConfig | None = None) -> tuple[MagicMock, MagicMock]:
    peer = MagicMock()
    peer.get_configuration.return_value = current or PeerConfig()
    return MagicMock(return_value=peer), peer


def test_exclude_a_person_by_their_number_from_status(cfg, runner):
    assert _status(runner, _review_client()).exit_code == 0
    peer_cls, peer = _peer_cls()

    result = _exclude(
        runner, ["peer", "exclude", "4"], _review_client(), peer_cls=peer_cls
    )

    assert result.exit_code == 0, result.stderr
    assert peer_cls.call_args.args[0] == "stats-1"
    peer.set_configuration.assert_called_once_with(PeerConfig(observe_me=False))
    assert json.loads(result.stdout) == {
        "peer_id": "stats-1",
        "display_name": "Usage Stats",
        "modeled": False,
    }


def test_exclude_a_person_by_display_name_or_id(cfg, runner):
    for ref in ("usage stats", "stats-1"):
        peer_cls, peer = _peer_cls()
        result = _exclude(
            runner, ["peer", "exclude", ref], _review_client(), peer_cls=peer_cls
        )
        assert result.exit_code == 0, result.stderr
        assert peer_cls.call_args.args[0] == "stats-1"


def test_a_name_two_people_share_is_ambiguous(cfg, runner):
    peer_cls, peer = _peer_cls()
    result = _exclude(
        runner, ["peer", "exclude", "Alex"], _review_client(), peer_cls=peer_cls
    )

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "AMBIGUOUS"
    assert sorted(error["details"]["matches"]) == ["alex-1", "alex-2"]
    peer.set_configuration.assert_not_called()


def test_an_unknown_person_is_never_created(cfg, runner):
    peer_cls, _ = _peer_cls()
    result = _exclude(
        runner, ["peer", "exclude", "Nobody"], _review_client(), peer_cls=peer_cls
    )

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "PEER_NOT_FOUND"
    peer_cls.assert_not_called()


def test_a_number_needs_a_status_listing_first(cfg, runner):
    peer_cls, _ = _peer_cls()
    result = _exclude(
        runner, ["peer", "exclude", "2"], _review_client(), peer_cls=peer_cls
    )

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "NO_LISTING"


def test_include_keeps_other_settings(cfg, runner):
    peer_cls, peer = _peer_cls()
    result = _exclude(
        runner, ["peer", "include", "Jessica"], _review_client(), peer_cls=peer_cls
    )

    assert result.exit_code == 0, result.stderr
    peer.set_configuration.assert_called_once_with(PeerConfig(observe_me=True))


def test_exclude_a_session_turns_its_reasoning_off(cfg, runner):
    assert _status(runner, _review_client()).exit_code == 0
    session = MagicMock()
    session.configuration = SessionConfiguration.model_validate(
        {"summary": {"enabled": True}}
    )
    client = _review_client()
    client._workspace_ensured = False
    ensured_during_read: list[bool] = []

    def sessions_read(**_kwargs):
        ensured_during_read.append(client._workspace_ensured)
        return iter([session])

    session.set_configuration.side_effect = lambda _config: ensured_during_read.append(
        client._workspace_ensured
    )

    sessions = MagicMock(side_effect=sessions_read)
    client.sessions = sessions

    result = _exclude(runner, ["session", "exclude", "2"], client)

    assert result.exit_code == 0, result.stderr
    # Read through the list, never a get-or-create, and without ensuring the
    # workspace (which would create it if it had just been deleted).
    sessions.assert_called_once_with(filters={"id": "random-1"})
    # Neither the read nor the update can create the workspace.
    assert ensured_during_read == [True, True]
    assert client._workspace_ensured is False
    [(sent,), _] = session.set_configuration.call_args
    assert sent.reasoning.enabled is False
    assert sent.summary.enabled is True


def test_a_session_deleted_since_the_listing_is_not_recreated(cfg, runner):
    result = _exclude(
        runner,
        ["session", "exclude", "#random"],
        _review_client(sessions=MagicMock(return_value=iter([]))),
    )

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "SESSION_NOT_FOUND"


def test_numbers_from_another_credential_are_not_used(cfg, runner):
    """Two tenants can share an instance and a workspace name."""
    assert _status(runner, _review_client(api_key="tenant-a")).exit_code == 0
    peer_cls, _ = _peer_cls()

    result = _exclude(
        runner,
        ["peer", "exclude", "4"],
        _review_client(api_key="tenant-b"),
        peer_cls=peer_cls,
    )

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "NO_LISTING"
    peer_cls.assert_not_called()


def test_exclusions_need_an_auto_workspace(cfg, runner):
    client = _client(ingest_peers=MagicMock(side_effect=_api_error(ConflictError, 409)))
    result = _exclude(runner, ["peer", "exclude", "Jessica"], client)

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "NOT_AUTO_WORKSPACE"


# --- derive ---------------------------------------------------------------------


def test_derive_releases_everything(cfg, runner):
    derive = MagicMock(return_value=IngestDeriveResponse(pending=58, remaining=0))
    client = _client(
        ingest_derive=derive, ingest_estimate=MagicMock(return_value=ESTIMATE)
    )
    with patch(
        "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
    ):
        result = runner.invoke(app, ["ingest", "derive", "-w", "ws1", "--yes"])

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == {"pending": 58, "remaining": 0}


def test_derive_watch_follows_the_queue_until_it_is_empty(cfg, runner):
    def queue(pending: int, in_progress: int) -> QueueStatusResponse:
        return QueueStatusResponse(
            total_work_units=10,
            completed_work_units=10 - pending - in_progress,
            in_progress_work_units=in_progress,
            pending_work_units=pending,
        )

    pending = STATUS.model_copy(
        update={"records": IngestRecordCounts(deferred=0, pending=5, queued=53)}
    )
    done = STATUS.model_copy(
        update={"records": IngestRecordCounts(deferred=0, pending=0, queued=58)}
    )
    client = _client(
        ingest_derive=MagicMock(
            return_value=IngestDeriveResponse(pending=58, remaining=0)
        ),
        ingest_estimate=MagicMock(return_value=ESTIMATE),
        # An empty queue with records still pending isn't finished.
        queue_status=MagicMock(
            side_effect=[queue(6, 2), queue(0, 0), queue(1, 1), queue(0, 0)]
        ),
        ingest_status=MagicMock(side_effect=[pending, pending, done, done]),
    )
    with (
        patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ),
        patch("honcho_cli.commands.ingest.time.sleep"),
    ):
        result = runner.invoke(
            app, ["ingest", "derive", "--watch", "-w", "ws1", "--yes"]
        )

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == {"released": 58, "finished": True}
    assert client.queue_status.call_count == 4


def _queue_left(n: int) -> QueueStatusResponse:
    return QueueStatusResponse(
        total_work_units=10,
        completed_work_units=10 - n,
        in_progress_work_units=n,
        pending_work_units=0,
    )


def _records(**counts: int) -> IngestRecordCounts:
    """Record counts as a server that reports derived and failed sends them."""
    return IngestRecordCounts.model_validate(
        {"deferred": 0, "pending": 0, "queued": 0, "derived": 0, "failed": 0, **counts}
    )


def test_derive_watch_follows_the_records_until_derived(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    steps = [
        _records(pending=5, queued=53),
        _records(queued=10, derived=48),
        _records(derived=56, failed=2),
        _records(derived=56, failed=2),
    ]
    client = _client(
        ingest_derive=MagicMock(
            return_value=IngestDeriveResponse(pending=58, remaining=0)
        ),
        ingest_estimate=MagicMock(return_value=ESTIMATE),
        ingest_status=MagicMock(
            side_effect=[STATUS.model_copy(update={"records": r}) for r in steps]
        ),
        # The receipts settled with one queue item still running: not done yet.
        queue_status=MagicMock(side_effect=[_queue_left(1), _queue_left(0)]),
    )
    with (
        patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ),
        patch("honcho_cli.commands.ingest.time.sleep"),
    ):
        result = runner.invoke(
            app, ["ingest", "derive", "--watch", "-w", "ws1", "--yes"]
        )

    assert result.exit_code == 0, result.stderr
    # Progress is this import's own records; the queue only confirms the end.
    assert client.queue_status.call_count == 2
    assert "48 derived · 10 to go" in result.stderr
    out = " ".join(result.stdout.split())
    assert "Derivation finished: 56 records derived, 2 failed." in out


def _stalled_watch(runner, queue: QueueStatusResponse):
    """Watch a workspace whose records stay queued, then let the queue empty."""
    stuck = STATUS.model_copy(update={"records": _records(queued=3, derived=2)})
    done = STATUS.model_copy(update={"records": _records(derived=5)})
    client = _client(
        ingest_derive=MagicMock(
            return_value=IngestDeriveResponse(pending=5, remaining=0)
        ),
        ingest_estimate=MagicMock(return_value=ESTIMATE),
        ingest_status=MagicMock(side_effect=[stuck, stuck, done]),
        queue_status=MagicMock(side_effect=[queue, _queue_left(0)]),
    )
    clock = iter(range(0, 1000, 100))
    with (
        patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ),
        patch("honcho_cli.commands.ingest.time.sleep"),
        patch("honcho_cli.commands.ingest.time.monotonic", lambda: next(clock)),
    ):
        return runner.invoke(app, ["ingest", "derive", "--watch", "-w", "ws1", "--yes"])


def test_derive_watch_says_still_running_when_units_are_in_progress(
    cfg, runner, monkeypatch
):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)

    result = _stalled_watch(runner, _queue_left(2))

    assert result.exit_code == 0, result.stderr
    err = " ".join(result.stderr.split())
    assert "still running" in err
    assert "waiting to batch" not in err


def test_derive_watch_says_waiting_to_batch_when_nothing_is_running(
    cfg, runner, monkeypatch
):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    idle = QueueStatusResponse(
        total_work_units=10,
        completed_work_units=9,
        in_progress_work_units=0,
        pending_work_units=1,
    )

    result = _stalled_watch(runner, idle)

    assert result.exit_code == 0, result.stderr
    err = " ".join(result.stderr.split())
    assert "waiting to batch" in err
    assert "still running" not in err


def test_derive_watch_separates_queue_wait_from_record_counts(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    steps = [_records(derived=48), _records(derived=48), _records(derived=48)]
    client = _client(
        ingest_derive=MagicMock(
            return_value=IngestDeriveResponse(pending=48, remaining=0)
        ),
        ingest_estimate=MagicMock(return_value=ESTIMATE),
        ingest_status=MagicMock(
            side_effect=[STATUS.model_copy(update={"records": r}) for r in steps]
        ),
        queue_status=MagicMock(side_effect=[_queue_left(7), _queue_left(0)]),
    )
    with (
        patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ),
        patch("honcho_cli.commands.ingest.time.sleep"),
    ):
        result = runner.invoke(
            app, ["ingest", "derive", "--watch", "-w", "ws1", "--yes"]
        )

    assert result.exit_code == 0, result.stderr
    err = " ".join(result.stderr.split())
    assert "48 derived · all records settled, waiting on 7 queue work units" in err
    assert "7 to go" not in err


def test_status_shows_derived_and_failed_records(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client = _review_client(
        ingest_status=MagicMock(
            return_value=STATUS.model_copy(
                update={"records": _records(queued=3, derived=50, failed=5)}
            )
        )
    )

    result = _status(runner, client)

    assert result.exit_code == 0, result.stderr
    line = " ".join(result.stdout.split())
    assert "3 queued · 50 derived · 5 failed" in line


AS_OF = datetime.datetime(2026, 12, 9, 12, tzinfo=datetime.UTC)


def _pace(days: int, tokens_per_month: int, *, partial: bool = False):
    return IngestEstimatePace(
        days=days,
        window_end=AS_OF,
        covered_days=float(days if not partial else 3),
        partial=partial,
        records=10,
        tokens=tokens_per_month // 4,
        tokens_per_month=tokens_per_month,
    )


ESTIMATE = IngestEstimateResponse(
    sources=[
        IngestEstimateSource(
            source="discord",
            source_instance="g1",
            first_import=IngestEstimateTotals(records=58, tokens=1200),
            pace=[_pace(7, 40_000), _pace(30, 36_000)],
        ),
        IngestEstimateSource(
            source="github",
            source_instance="org1",
            first_import=IngestEstimateTotals(records=4, tokens=34),
            pace=[_pace(7, 900, partial=True), _pace(30, 900, partial=True)],
        ),
    ],
    total=IngestEstimateTotal(
        first_import=IngestEstimateTotals(records=62, tokens=1234),
        pace=[
            IngestEstimateTotalPace(days=7, tokens_per_month=40_900),
            IngestEstimateTotalPace(days=30, tokens_per_month=36_900),
        ],
    ),
    as_of=AS_OF,
    dry_run=True,
)


def _run(runner, args: list[str], client: MagicMock, **invoke) -> Result:
    with patch(
        "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
    ):
        return runner.invoke(app, args, **invoke)


def test_estimate_prints_a_row_per_source_and_a_total(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client = _client(ingest_estimate=MagicMock(return_value=ESTIMATE))

    result = _run(runner, ["ingest", "estimate", "-w", "ws1"], client)

    assert result.exit_code == 0, result.stderr
    out = result.stdout
    assert "discord" in out and "github" in out and "Total" in out
    assert "1,234" in out and "40,900" in out and "36,900" in out
    assert "Per month (7d)" in out and "Per month (30d)" in out
    assert "900*" in out
    client.ingest_estimate.assert_called_once_with(
        days=None, source=None, source_instance=None
    )


def test_estimate_json_is_the_server_response(cfg, runner):
    client = _client(ingest_estimate=MagicMock(return_value=ESTIMATE))

    result = _run(
        runner,
        ["ingest", "estimate", "-w", "ws1", "--days", "7", "--source", "github"],
        client,
    )

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == ESTIMATE.model_dump(mode="json")
    client.ingest_estimate.assert_called_once_with(
        days=[7], source="github", source_instance=None
    )


def _derive_client(**extra) -> MagicMock:
    methods = {
        "ingest_estimate": MagicMock(return_value=ESTIMATE),
        "ingest_derive": MagicMock(
            return_value=IngestDeriveResponse(pending=62, remaining=0)
        ),
        "ingest_status": MagicMock(return_value=STATUS),
    }
    return _client(**{**methods, **extra})


def test_derive_asks_and_releases_on_yes_with_created_before(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client = _derive_client()

    result = _run(runner, ["ingest", "derive", "-w", "ws1"], client, input="y\n")

    assert result.exit_code == 0, result.stderr
    assert "Derive 62 records (1,234 tokens)?" in result.stdout
    client.ingest_derive.assert_called_once_with(
        source=None, source_instance=None, created_before=AS_OF
    )


def test_derive_releases_nothing_on_no(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client = _derive_client()

    result = _run(runner, ["ingest", "derive", "-w", "ws1"], client, input="n\n")

    assert result.exit_code == 1
    client.ingest_derive.assert_not_called()


def _estimate_with_dry_runs(**on: bool) -> IngestEstimateResponse:
    """ESTIMATE, with each source's dry run on or off by source name."""
    return ESTIMATE.model_copy(
        update={
            "sources": [
                s.model_copy(update={"dry_run": on.get(s.source, False)})
                for s in ESTIMATE.sources
            ],
            "dry_run": any(on.values()),
        }
    )


def _derive_output(runner, estimate: IngestEstimateResponse, *args: str) -> str:
    client = _derive_client(ingest_estimate=MagicMock(return_value=estimate))
    result = _run(runner, ["ingest", "derive", "-w", "ws1", *args], client, input="n\n")
    return " ".join(result.stdout.split())


def test_derive_names_the_dry_runs_it_ends(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)

    out = _derive_output(runner, _estimate_with_dry_runs(discord=True))

    assert "This ends the dry run of every source: discord/g1" in out
    assert "github/org1" not in out.split("This ends")[1].split(".")[0]
    assert "whole workspace" not in out


def test_derive_says_how_many_accounts_the_organizer_linked(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    estimate = _estimate_with_dry_runs(discord=True)
    estimate = estimate.model_copy(
        update={
            "sources": [
                s.model_copy(
                    update={"organizer_linked": 2 if s.source == "discord" else 0}
                )
                for s in estimate.sources
            ]
        }
    )

    out = _derive_output(runner, estimate)

    assert "The organizer linked 2 accounts of discord/g1 on its own" in out
    assert "--status applied" in out


def test_derive_says_nothing_of_links_when_the_organizer_made_none(
    cfg, runner, monkeypatch
):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)

    out = _derive_output(runner, _estimate_with_dry_runs(discord=True))

    assert "The organizer linked" not in out


def test_derive_of_every_source_warns_about_sources_it_doesnt_list(
    cfg, runner, monkeypatch
):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)

    # A followed source with nothing waiting isn't in the estimate, but its dry
    # run ends too.
    out = _derive_output(runner, _estimate_with_dry_runs(discord=True))

    assert "any not listed here" in out
    assert "Other sources stay in theirs" not in out


def test_derive_of_one_source_says_the_others_stay_in_theirs(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)

    out = _derive_output(
        runner,
        _estimate_with_dry_runs(discord=True, github=True),
        "--source",
        "github",
    )

    assert "This ends the dry run of github/org1" in out
    assert "Other sources stay in theirs" in out


def test_derive_against_an_older_server_warns_about_the_whole_workspace(
    cfg, runner, monkeypatch
):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    # An older server's sources carry no dry_run, so the SDK fills in False.
    older = IngestEstimateResponse.model_validate(
        {
            **ESTIMATE.model_dump(mode="json"),
            "dry_run": True,
            "sources": [
                {k: v for k, v in s.model_dump(mode="json").items() if k != "dry_run"}
                for s in ESTIMATE.sources
            ],
        }
    )

    out = _derive_output(runner, older, "--source", "github")

    assert "This ends the dry run for the whole workspace" in out
    assert "Other sources stay in theirs" not in out
    assert "not imported yet" not in out


def test_derive_says_nothing_of_dry_runs_already_ended(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)

    out = _derive_output(runner, _estimate_with_dry_runs())

    assert "dry run" not in out


def test_derive_without_a_tty_needs_yes(cfg, runner):
    client = _derive_client()

    result = _run(runner, ["ingest", "derive", "-w", "ws1"], client)

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "CONFIRMATION_REQUIRED"
    client.ingest_derive.assert_not_called()


def test_derive_json_needs_yes(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client = _derive_client()

    result = _run(runner, ["ingest", "derive", "-w", "ws1", "--json"], client)

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "CONFIRMATION_REQUIRED"
    client.ingest_derive.assert_not_called()


def test_derive_source_passes_the_filter(cfg, runner):
    client = _derive_client()

    result = _run(
        runner,
        ["ingest", "derive", "-w", "ws1", "--yes", "--source", "github"],
        client,
    )

    assert result.exit_code == 0, result.stderr
    client.ingest_estimate.assert_called_once_with(
        source="github", source_instance=None
    )
    client.ingest_derive.assert_called_once_with(
        source="github", source_instance=None, created_before=AS_OF
    )


def test_derive_source_instance_needs_source(cfg, runner):
    client = _derive_client()

    result = _run(
        runner,
        ["ingest", "derive", "-w", "ws1", "--yes", "--source-instance", "g1"],
        client,
    )

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "INVALID_ARGUMENT"
    client.ingest_derive.assert_not_called()


def test_derive_with_nothing_deferred_does_not_ask(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    empty = ESTIMATE.model_copy(
        update={
            "total": IngestEstimateTotal(
                first_import=IngestEstimateTotals(records=0, tokens=0), pace=[]
            )
        }
    )
    nothing = STATUS.model_copy(
        update={"records": IngestRecordCounts(deferred=0, pending=0, queued=58)}
    )
    client = _derive_client(
        ingest_estimate=MagicMock(return_value=empty),
        ingest_status=MagicMock(return_value=nothing),
    )

    result = _run(runner, ["ingest", "derive", "-w", "ws1"], client)

    assert result.exit_code == 0, result.stderr
    assert "Nothing to derive." in result.stdout
    client.ingest_derive.assert_not_called()


def test_derive_source_with_nothing_waiting_does_not_end_the_dry_run(
    cfg, runner, monkeypatch
):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    empty = ESTIMATE.model_copy(
        update={
            "total": IngestEstimateTotal(
                first_import=IngestEstimateTotals(records=0, tokens=0), pace=[]
            )
        }
    )
    # Another source still has deferred records workspace-wide.
    client = _derive_client(ingest_estimate=MagicMock(return_value=empty))

    result = _run(
        runner,
        ["ingest", "derive", "-w", "ws1", "--yes", "--source", "github"],
        client,
    )

    assert result.exit_code == 0, result.stderr
    assert "Nothing to derive." in result.stdout
    client.ingest_derive.assert_not_called()


def test_derive_on_a_server_without_the_estimate_still_derives(cfg, runner):
    client = _derive_client(
        ingest_estimate=MagicMock(side_effect=NotFoundError("Not Found"))
    )

    result = _run(runner, ["ingest", "derive", "-w", "ws1", "--yes"], client)

    assert result.exit_code == 0, result.stderr
    client.ingest_derive.assert_called_once_with(
        source=None, source_instance=None, created_before=None
    )


def test_derive_source_on_a_server_without_the_estimate_is_refused(cfg, runner):
    client = _derive_client(
        ingest_estimate=MagicMock(side_effect=NotFoundError("Not Found"))
    )

    result = _run(
        runner,
        ["ingest", "derive", "-w", "ws1", "--yes", "--source", "github"],
        client,
    )

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "ESTIMATE_UNSUPPORTED"
    client.ingest_derive.assert_not_called()


def test_derive_in_a_missing_workspace_reports_it(cfg, runner):
    client = _derive_client(
        ingest_estimate=MagicMock(side_effect=NotFoundError("Not Found")),
        ingest_status=MagicMock(side_effect=NotFoundError("Not Found")),
    )

    result = _run(runner, ["ingest", "derive", "-w", "ws1", "--yes"], client)

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "WORKSPACE_NOT_FOUND"
    client.ingest_derive.assert_not_called()


def test_derive_watch_with_nothing_deferred_still_watches(cfg, runner):
    empty = ESTIMATE.model_copy(
        update={
            "total": IngestEstimateTotal(
                first_import=IngestEstimateTotals(records=0, tokens=0), pace=[]
            )
        }
    )
    done = STATUS.model_copy(
        update={"records": IngestRecordCounts(deferred=0, pending=0, queued=58)}
    )
    client = _derive_client(
        ingest_estimate=MagicMock(return_value=empty),
        ingest_status=MagicMock(return_value=done),
        queue_status=MagicMock(
            return_value=QueueStatusResponse(
                total_work_units=1,
                completed_work_units=1,
                in_progress_work_units=0,
                pending_work_units=0,
            )
        ),
    )

    with patch("honcho_cli.commands.ingest.time.sleep"):
        result = _run(
            runner, ["ingest", "derive", "--watch", "--yes", "-w", "ws1"], client
        )

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == {"released": 0, "finished": True}
    client.queue_status.assert_called()
    client.ingest_derive.assert_not_called()


def test_status_shows_which_sources_are_in_their_dry_run(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    status = STATUS.model_copy(
        update={
            "dry_runs": [
                IngestSourceDryRun(
                    source="discord", source_instance="g1", dry_run=True
                ),
                IngestSourceDryRun(
                    source="github", source_instance="org1", dry_run=False
                ),
            ]
        }
    )

    result = _status(
        runner, _review_client(ingest_status=MagicMock(return_value=status))
    )

    assert result.exit_code == 0, result.stderr
    line = " ".join(result.stdout.split())
    assert "Dry run: on for discord/g1 · ended for github/org1" in line


def test_status_shows_the_first_import_line(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client = _review_client(ingest_estimate=MagicMock(return_value=ESTIMATE))

    result = _status(runner, client)

    assert result.exit_code == 0, result.stderr
    line = " ".join(result.stdout.split())
    assert (
        "First import: 1,234 tokens to derive. Run `honcho ingest estimate` for the"
        " breakdown" in line
    )
    assert "waiting to be derived" not in line


def test_status_falls_back_when_the_server_has_no_estimate(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client = _review_client(
        ingest_estimate=MagicMock(side_effect=NotFoundError("Not Found"))
    )

    result = _status(runner, client)

    assert result.exit_code == 0, result.stderr
    assert "1,234 tokens waiting to be derived" in " ".join(result.stdout.split())


# --- workspace create --auto ---------------------------------------------------------


def test_workspace_create_auto_asks_for_an_auto_workspace(cfg, runner):
    created = MagicMock()
    honcho_cls = MagicMock(return_value=created)
    with (
        patch(
            "honcho_cli.commands.workspace.get_client",
            return_value=(_client(), _config("")),
        ),
        patch("honcho_cli.commands.workspace.Honcho", honcho_cls),
    ):
        result = runner.invoke(app, ["workspace", "create", "acme", "--auto"])

    assert result.exit_code == 0, result.stderr
    assert honcho_cls.call_args.kwargs["auto"] is True
    assert json.loads(result.stdout) == {"workspace_id": "acme", "auto": True}


def test_workspace_create_auto_on_a_regular_workspace_explains(cfg, runner):
    created = MagicMock()
    created.get_configuration.side_effect = _api_error(ConflictError, 409)
    with (
        patch(
            "honcho_cli.commands.workspace.get_client",
            return_value=(_client(), _config("")),
        ),
        patch("honcho_cli.commands.workspace.Honcho", MagicMock(return_value=created)),
    ):
        result = runner.invoke(app, ["workspace", "create", "acme", "--auto"])

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "NOT_AUTO_WORKSPACE"


# --- reset, link, unlink ----------------------------------------------------------


def test_reset_asks_first_and_waits_for_the_deletion(cfg, runner):
    from honcho.api_types import IngestResetResponse

    deleting = STATUS.model_copy(update={"sessions_being_deleted": 2})
    done = STATUS.model_copy(update={"sessions_being_deleted": 0})
    client = _client(
        ingest_reset=MagicMock(return_value=IngestResetResponse(sessions=["a", "b"])),
        ingest_status=MagicMock(side_effect=[deleting, done]),
    )
    with (
        patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ),
        patch("honcho_cli.commands.ingest.time.sleep"),
    ):
        refused = runner.invoke(app, ["ingest", "reset", "-w", "ws1"])
        result = runner.invoke(app, ["ingest", "reset", "-w", "ws1", "--yes"])

    assert refused.exit_code == 1
    assert json.loads(refused.stderr)["error"]["code"] == "CONFIRMATION_REQUIRED"
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == {"sessions": 2, "waited": True}
    assert client.ingest_reset.call_count == 1
    assert client.ingest_status.call_count == 2


def test_link_resolves_people_and_keeps_the_first(cfg, runner):
    from honcho.api_types import IngestLinkResponse

    assert _status(runner, _review_client()).exit_code == 0
    link = MagicMock(
        return_value=IngestLinkResponse(
            peer_id="jess-1", merged=["stats-1"], accounts=PEOPLE[0].accounts
        )
    )
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_review_client(ingest_link=link), _config()),
    ):
        result = runner.invoke(app, ["ingest", "link", "1", "Usage Stats", "-w", "ws1"])

    assert result.exit_code == 0, result.stderr
    link.assert_called_once_with(["jess-1", "stats-1"])


def test_a_refused_link_says_why(cfg, runner):
    link = MagicMock(
        side_effect=ConflictError("Peer stats-1 already has messages. Reset the import")
    )
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_review_client(ingest_link=link), _config()),
    ):
        result = runner.invoke(
            app, ["ingest", "link", "jess-1", "stats-1", "-w", "ws1"]
        )

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "LINK_REFUSED"
    assert "Reset the import" in error["message"]


def test_link_needs_two_people(cfg, runner):
    result = runner.invoke(app, ["ingest", "link", "jess-1", "-w", "ws1"])
    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "INVALID_ARGUMENT"


def test_unlink_finds_the_account_by_name_or_source_and_id(cfg, runner):
    from honcho.api_types import IngestUnlinkResponse

    linked = _person("jess-1", "Jessica", 30).model_copy(
        update={
            "accounts": [
                IngestAccount(
                    source="discord",
                    source_instance="g1",
                    id="u1",
                    display_name="Jessica",
                ),
                IngestAccount(
                    source="github",
                    source_instance="acme",
                    id="g9",
                    display_name="jessd",
                ),
            ]
        }
    )
    for ref in ("jessd", "github:g9", "g9"):
        unlink = MagicMock(
            return_value=IngestUnlinkResponse(
                peer_id="jessd-1", account=linked.accounts[1]
            )
        )
        client = _client(
            ingest_peers=MagicMock(return_value=iter([linked])), ingest_unlink=unlink
        )
        with patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ):
            result = runner.invoke(
                app, ["ingest", "unlink", "Jessica", ref, "-w", "ws1"]
            )

        assert result.exit_code == 0, result.stderr
        unlink.assert_called_once_with(
            "jess-1", source="github", source_instance="acme", account_id="g9"
        )


def test_unlink_of_an_unknown_account_lists_the_persons_accounts(cfg, runner):
    client = _client(ingest_peers=MagicMock(return_value=iter(PEOPLE)))
    with patch(
        "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
    ):
        result = runner.invoke(
            app, ["ingest", "unlink", "Jessica", "nope", "-w", "ws1"]
        )

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "ACCOUNT_NOT_FOUND"
    assert error["details"]["accounts"] == ["discord:jess-1 (Jessica)"]


def test_link_can_keep_a_peer_no_import_created(cfg, runner):
    from honcho.api_types import IngestLinkResponse

    link = MagicMock(
        return_value=IngestLinkResponse(
            peer_id="alice", merged=["stats-1"], accounts=[]
        )
    )
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_review_client(ingest_link=link), _config()),
    ):
        result = runner.invoke(app, ["ingest", "link", "alice", "stats-1", "-w", "ws1"])

    assert result.exit_code == 0, result.stderr
    link.assert_called_once_with(["alice", "stats-1"])


def test_unlink_reads_an_account_id_that_contains_a_colon(cfg, runner):
    from honcho.api_types import IngestUnlinkResponse

    account = IngestAccount(
        source="github", source_instance="acme", id="org:user", display_name="org-user"
    )
    person = _person("jess-1", "Jessica", 30).model_copy(update={"accounts": [account]})
    for ref in ("org:user", "github:org:user"):
        unlink = MagicMock(
            return_value=IngestUnlinkResponse(peer_id="x-1", account=account)
        )
        client = _client(
            ingest_peers=MagicMock(return_value=iter([person])), ingest_unlink=unlink
        )
        with patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ):
            result = runner.invoke(
                app, ["ingest", "unlink", "Jessica", ref, "-w", "ws1"]
            )

        assert result.exit_code == 0, (ref, result.stderr)
        unlink.assert_called_once_with(
            "jess-1", source="github", source_instance="acme", account_id="org:user"
        )


def test_keep_takes_a_peer_id_literally(cfg, runner):
    """An ID that reads like a list number or an imported person's name."""
    from honcho.api_types import IngestLinkResponse

    for kept in ("123", "jessica"):
        link = MagicMock(
            return_value=IngestLinkResponse(
                peer_id=kept, merged=["stats-1"], accounts=[]
            )
        )
        with patch(
            "honcho_cli.commands.ingest.get_client",
            return_value=(_review_client(ingest_link=link), _config()),
        ):
            result = runner.invoke(
                app, ["ingest", "link", "--keep", kept, "stats-1", "-w", "ws1"]
            )

        assert result.exit_code == 0, result.stderr
        link.assert_called_once_with([kept, "stats-1"])


def test_link_with_reset_finds_people_before_resetting(cfg, runner):
    """After a reset everyone has 0 messages and the list re-sorts."""
    from honcho.api_types import IngestLinkResponse, IngestResetResponse

    assert _status(runner, _review_client()).exit_code == 0
    calls: list[str] = []
    done = STATUS.model_copy(update={"sessions_being_deleted": 0})
    client = _review_client(
        ingest_reset=MagicMock(
            side_effect=lambda: (
                calls.append("reset") or IngestResetResponse(sessions=["s"])
            )
        ),
        ingest_link=MagicMock(
            side_effect=lambda ids: (
                calls.append(f"link {ids}")
                or IngestLinkResponse(peer_id=ids[0], merged=ids[1:], accounts=[])
            )
        ),
    )
    client.ingest_status = MagicMock(return_value=done)
    with patch(
        "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
    ):
        result = runner.invoke(
            app, ["ingest", "link", "1", "4", "--reset", "--yes", "-w", "ws1"]
        )

    assert result.exit_code == 0, result.stderr
    assert calls == ["reset", "link ['jess-1', 'stats-1']"]


def test_a_refused_link_suggests_reset(cfg, runner):
    link = MagicMock(
        side_effect=ConflictError(
            "Peer stats-1 already has messages. Reset the import first."
        )
    )
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_review_client(ingest_link=link), _config()),
    ):
        result = runner.invoke(
            app, ["ingest", "link", "jess-1", "stats-1", "-w", "ws1"]
        )

    assert result.exit_code == 1
    assert "--reset" in json.loads(result.stderr)["error"]["message"]


def test_reset_before_link_needs_confirmation(cfg, runner):
    link = MagicMock()
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_review_client(ingest_link=link), _config()),
    ):
        result = runner.invoke(
            app, ["ingest", "link", "jess-1", "stats-1", "--reset", "-w", "ws1"]
        )

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "CONFIRMATION_REQUIRED"
    link.assert_not_called()


_EXPERIMENTAL = [
    ["ingest", "import", "records.jsonl", "-w", "ws1"],
    ["ingest", "status", "-w", "ws1"],
    ["ingest", "derive", "-w", "ws1"],
    ["ingest", "reset", "-w", "ws1", "--yes"],
    ["ingest", "link", "1", "2", "-w", "ws1"],
    ["ingest", "unlink", "1", "alex", "-w", "ws1"],
    ["ingest", "from", "github", "-w", "ws1"],
    ["ingest", "suggestions", "-w", "ws1"],
    ["ingest", "suggestions", "accept", "1", "-w", "ws1"],
    ["ingest", "suggestions", "dismiss", "1", "-w", "ws1"],
    ["peer", "exclude", "1", "-w", "ws1"],
    ["peer", "include", "1", "-w", "ws1"],
    ["session", "exclude", "1", "-w", "ws1"],
    ["session", "include", "1", "-w", "ws1"],
    ["workspace", "create", "ws1", "--auto"],
]


@pytest.mark.parametrize("args", _EXPERIMENTAL, ids=lambda a: " ".join(a[:2]))
def test_experimental_commands_are_off_unless_opted_in(cfg, runner, monkeypatch, args):
    monkeypatch.delenv("HONCHO_EXPERIMENTAL")
    reached = MagicMock(side_effect=AssertionError("ran without opting in"))
    with (
        patch("honcho_cli.commands.ingest.get_client", reached),
        patch("honcho_cli.commands.workspace.get_client", reached),
    ):
        result = runner.invoke(app, ["--json", *args])

    assert result.exit_code == 1, result.output
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "EXPERIMENTAL"
    assert "HONCHO_EXPERIMENTAL=1" in error["message"]
    reached.assert_not_called()


def test_a_plain_workspace_create_needs_no_opt_in(cfg, runner, monkeypatch):
    monkeypatch.delenv("HONCHO_EXPERIMENTAL")
    client = MagicMock()
    with (
        patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, _config())
        ),
        patch(
            "honcho_cli.commands.workspace._with_workspace", return_value=MagicMock()
        ),
    ):
        result = runner.invoke(app, ["workspace", "create", "ws1"])

    assert result.exit_code == 0, result.output


def test_experimental_commands_say_so_in_help(cfg, runner, monkeypatch):
    monkeypatch.delenv("HONCHO_EXPERIMENTAL")

    ingest_help = runner.invoke(app, ["ingest", "--help"])
    peer_help = runner.invoke(app, ["peer", "--help"])

    assert ingest_help.exit_code == 0
    assert "HONCHO_EXPERIMENTAL=1" in ingest_help.output
    for name in ("import", "status", "derive", "reset", "link", "unlink"):
        command_help = runner.invoke(app, ["ingest", name, "--help"])
        assert command_help.exit_code == 0, name
        assert "Experimental:" in command_help.output, name
    assert "Experimental:" in peer_help.output


def test_the_refusal_honors_a_commands_own_json_flag(cfg, runner, monkeypatch):
    # In a terminal, only `--json` makes the error JSON; here it comes after
    # the command, where the command itself parses it.
    monkeypatch.delenv("HONCHO_EXPERIMENTAL")
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)

    result = runner.invoke(app, ["ingest", "derive", "-w", "ws1", "--json"])

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "EXPERIMENTAL"


# --- import --check -------------------------------------------------------------


def _no_client(*_args, **_kwargs):
    raise AssertionError("--check needs no workspace or credentials")


def test_import_check_validates_without_sending(cfg, runner, tmp_path):
    path = _jsonl(tmp_path, [_record(0), *_bot_thread()[1:]])
    with patch("honcho_cli.commands.ingest.get_client", _no_client):
        result = runner.invoke(app, ["ingest", "import", str(path), "--check"])

    assert result.exit_code == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["valid"] is True
    assert summary["records"] == 4
    assert summary["invalid"] == 0
    assert summary["sources"] == {"discord:g1": 4}
    assert summary["containers"] == 1
    assert summary["bot_records"] == 2
    # The bot post no one answered is held back; the one a person replied to isn't.
    assert summary["bot_records_held_back"] == 1
    assert summary["would_send"] == 3


def test_import_check_lists_every_invalid_line(cfg, runner, tmp_path):
    bad = {**_record(1)}
    del bad["source"]
    path = tmp_path / "records.jsonl"
    path.write_text(
        json.dumps(_record(0))
        + "\n"
        + json.dumps(bad)
        + "\n"
        + json.dumps(_record(2))
        + "\nnot json\n"
    )
    with patch("honcho_cli.commands.ingest.get_client", _no_client):
        result = runner.invoke(app, ["ingest", "import", str(path), "--check"])

    assert result.exit_code == 1
    summary = json.loads(result.stdout)
    assert summary["valid"] is False
    assert summary["invalid"] == 2
    assert [e["line"] for e in summary["errors"]] == [2, 4]
    assert summary["errors"][0]["error"].startswith("source:")


def test_import_check_takes_deletes_and_reports_lines_that_arent_objects(
    cfg, runner, tmp_path
):
    delete = {
        "op": "delete",
        "source": "discord",
        "source_instance": "g1",
        "source_id": "m9",
    }
    path = tmp_path / "records.jsonl"
    path.write_text(
        json.dumps(_record(0)) + "\n" + json.dumps(delete) + "\nnull\n[1, 2]\n"
    )
    with patch("honcho_cli.commands.ingest.get_client", _no_client):
        result = runner.invoke(app, ["ingest", "import", str(path), "--check"])

    assert result.exit_code == 1
    summary = json.loads(result.stdout)
    assert (summary["deletes"], summary["invalid"]) == (1, 2)
    assert [e["line"] for e in summary["errors"]] == [3, 4]
    assert "JSON object" in summary["errors"][0]["error"]


# --- ingest from ----------------------------------------------------------------


class _FakeSource:
    help = "A fake chat"

    def __init__(
        self, containers: dict[str, list[dict[str, Any]]], code: int = 0
    ) -> None:
        self.containers = containers
        self.code = code
        self.argv: list[str] | None = None

    def main(self, argv, sink):
        self.argv = argv
        if "--help" in argv:
            print("usage: honcho ingest from fake [--guild ID]")
            raise SystemExit(0)
        for name, records in self.containers.items():
            sink.container(name)
            for record in records:
                sink.record(record)
        return self.code


class _FakePoint:
    def __init__(self, name: str, source: object) -> None:
        self.name = name
        self.value = f"fake_connector:{name.upper()}"
        self._source = source

    def load(self):
        return self._source


def _installed(**sources):
    return patch(
        "honcho_cli.ingest_sources.installed",
        return_value={name: _FakePoint(name, src) for name, src in sources.items()},
    )


def _from(runner, args, client, **sources):
    with (
        _installed(**sources),
        patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ),
    ):
        return runner.invoke(app, ["ingest", "from", *args])


def _sending_client():
    ingest = MagicMock(side_effect=lambda chunk, derive: _ingest_response(len(chunk)))
    return _client(ingest=ingest, ingest_status=MagicMock(return_value=STATUS)), ingest


def test_from_lists_the_installed_sources(cfg, runner):
    with (
        _installed(fake=_FakeSource({})),
        patch("honcho_cli.commands.ingest.get_client", _no_client),
    ):
        result = runner.invoke(app, ["ingest", "from"])

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == [
        {"source": "fake", "help": "A fake chat", "entry_point": "fake_connector:FAKE"}
    ]


def test_from_runs_the_source_and_imports_each_container(cfg, runner):
    source = _FakeSource({"#dev": [_record(0)], "#ci": _bot_thread()[1:]})
    client, ingest = _sending_client()

    result = _from(
        runner,
        ["fake", "--guild", "1", "-w", "ws1", "--token-file", "t"],
        client,
        fake=source,
    )

    assert result.exit_code == 0, result.stderr
    # Everything that isn't this command's own goes to the source.
    assert source.argv == ["--guild", "1", "--token-file", "t"]
    sent = [r.source_id for (chunk,), _ in ingest.call_args_list for r in chunk]
    # #ci's unanswered bot post is held back; the rest are sent, a container at a time.
    assert sent == ["m0", "m2", "m3"]
    assert all(kwargs == {"derive": "later"} for _, kwargs in ingest.call_args_list)
    summary = json.loads(result.stdout)
    assert summary["source"] == "fake"
    assert summary["containers"] == 2
    assert summary["records"] == 3
    assert summary["bot_records_held_back"] == 1


class _Notetaker(_FakeSource):
    """A source whose bot records are its content, as a notetaker's summaries are."""

    bots = "all"


def test_from_takes_the_sources_own_bots_default(cfg, runner):
    client, ingest = _sending_client()

    result = _from(
        runner,
        ["fake", "-w", "ws1"],
        client,
        fake=_Notetaker({"#ci": _bot_thread()[1:]}),
    )

    assert result.exit_code == 0, result.stderr
    sent = [r.source_id for (chunk,), _ in ingest.call_args_list for r in chunk]
    assert sent == ["m1", "m2", "m3"]
    assert json.loads(result.stdout)["bot_records_held_back"] == 0


def test_from_bots_given_overrides_the_sources_default(cfg, runner):
    client, ingest = _sending_client()

    result = _from(
        runner,
        ["fake", "-w", "ws1", "--bots", "interacted"],
        client,
        fake=_Notetaker({"#ci": _bot_thread()[1:]}),
    )

    assert result.exit_code == 0, result.stderr
    sent = [r.source_id for (chunk,), _ in ingest.call_args_list for r in chunk]
    assert sent == ["m2", "m3"]
    assert json.loads(result.stdout)["bot_records_held_back"] == 1


def test_from_an_unknown_source_is_an_error(cfg, runner):
    client, _ = _sending_client()

    result = _from(runner, ["nope", "-w", "ws1"], client, fake=_FakeSource({}))

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "UNKNOWN_SOURCE"
    assert "fake" in error["message"]


def test_from_passes_help_to_the_source_without_credentials(cfg, runner):
    with (
        _installed(fake=_FakeSource({})),
        patch("honcho_cli.commands.ingest.get_client", _no_client),
    ):
        result = runner.invoke(app, ["ingest", "from", "fake", "--help"])

    assert result.exit_code == 0
    assert "usage: honcho ingest from fake" in result.stdout


def test_from_refuses_a_workspace_that_isnt_auto_before_reading(cfg, runner):
    source = _FakeSource({"#dev": [_record(0)]})
    client = _client(
        ingest_status=MagicMock(side_effect=_api_error(ConflictError, 409))
    )

    result = _from(runner, ["fake", "-w", "ws1"], client, fake=source)

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "NOT_AUTO_WORKSPACE"
    assert source.argv is None  # never ran


def test_from_names_the_container_of_an_invalid_record(cfg, runner):
    bad = {**_record(1)}
    del bad["source"]
    client, ingest = _sending_client()

    result = _from(
        runner,
        ["fake", "-w", "ws1"],
        client,
        fake=_FakeSource({"#dev": [_record(0)], "#random": [bad]}),
    )

    assert result.exit_code == 1
    # What was stored before the error is said first; the error comes last.
    assert "1 records were stored before this" in result.stderr
    error = json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "INVALID_RECORD"
    assert error["details"]["container"] == "#random"
    # The container before it was complete, and was sent.
    assert [r.source_id for (chunk,), _ in ingest.call_args_list for r in chunk] == [
        "m0"
    ]


def test_from_sends_what_it_read_and_keeps_the_source_exit_code(cfg, runner):
    client, ingest = _sending_client()

    result = _from(
        runner,
        ["fake", "-w", "ws1"],
        client,
        fake=_FakeSource({"#dev": [_record(0)]}, code=1),
    )

    assert result.exit_code == 1
    assert ingest.called
    assert json.loads(result.stdout)["records"] == 1


def test_from_reports_a_source_message(cfg, runner):
    class Refusing(_FakeSource):
        def main(self, argv, sink):
            raise SystemExit("no channels match --channel 9")

    client, _ = _sending_client()

    result = _from(runner, ["fake", "-w", "ws1"], client, fake=Refusing({}))

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "SOURCE_ERROR"
    assert "no channels match" in error["message"]


def test_import_check_applies_the_servers_rules(cfg, runner, tmp_path):
    long = {**_record(1), "content": "x" * 25_001}
    slashed = {**_record(2), "source": "bad/source"}
    path = _jsonl(tmp_path, [_record(0), long, slashed])
    with patch("honcho_cli.commands.ingest.get_client", _no_client):
        result = runner.invoke(app, ["ingest", "import", str(path), "--check"])

    assert result.exit_code == 1
    errors = json.loads(result.stdout)["errors"]
    assert [e["line"] for e in errors] == [2, 3]
    assert "25,001 characters" in errors[0]["error"]
    assert errors[1]["error"].startswith("source:")


def test_from_wants_the_source_name_first(cfg, runner):
    client, _ = _sending_client()

    result = _from(
        runner, ["--token-file", "t", "fake", "-w", "ws1"], client, fake=_FakeSource({})
    )

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "INVALID_ARGUMENT"


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_from_help_shows_its_options_and_the_sources(cfg, runner, monkeypatch, flag):
    # Like `--help` on the other ingest commands: no opt-in needed, and text
    # even when the output isn't a terminal (as under the test runner).
    monkeypatch.delenv("HONCHO_EXPERIMENTAL")
    with (
        _installed(fake=_FakeSource({})),
        patch("honcho_cli.commands.ingest.get_client", _no_client),
    ):
        result = runner.invoke(app, ["ingest", "from", flag])

    assert result.exit_code == 0, result.output
    # Typer styles help under GitHub Actions, splitting `--bots` with escapes.
    text = click.unstyle(result.stdout)
    assert "Experimental:" in text
    assert "--bots" in text
    assert "fake" in text


def test_a_sources_help_needs_no_opt_in(cfg, runner, monkeypatch):
    monkeypatch.delenv("HONCHO_EXPERIMENTAL")
    with (
        _installed(fake=_FakeSource({})),
        patch("honcho_cli.commands.ingest.get_client", _no_client),
    ):
        result = runner.invoke(app, ["ingest", "from", "fake", "--help"])

    assert result.exit_code == 0, result.output
    assert "usage: honcho ingest from fake" in result.stdout


# --- suggestions --------------------------------------------------------------


def _suggestion(n: int, confidence: str = "high", **changes) -> IngestSuggestion:
    data = {
        "id": f"sg{n}",
        "kind": "same_peer",
        "confidence": confidence,
        "score": 3.0 - n,
        "status": "open",
        "linked": False,
        "accounts": [
            {"source": "discord", "source_instance": "g1", "id": f"d{n}",
             "display_name": "Alex", "handle": "alex_d", "peer_id": f"alex-{n}",
             "records": 3},
            {"source": "github", "source_instance": "github-com", "id": f"g{n}",
             "display_name": "alexdev", "handle": "alexdev", "peer_id": f"alexdev-{n}",
             "records": 1},
        ],
        "evidence": [
            {"signal": "self_reference", "level": "strong",
             "detail": "discord account alex_d gives alexdev on github as its own"},
        ],
        "stage": "rules",
        "refreshed_at": "2026-11-19T20:00:00Z",
    }  # fmt: skip
    data.update(changes)
    return IngestSuggestion.model_validate(data)


SUGGESTIONS = [_suggestion(1), _suggestion(2, "low")]


class _Page(list[Any]):
    total = len(SUGGESTIONS)


def _suggestions_client(**extra) -> MagicMock:
    return _client(
        ingest_refresh_suggestions=MagicMock(return_value=True),
        ingest_status=MagicMock(return_value=STATUS),
        ingest_suggestions=MagicMock(return_value=_Page(SUGGESTIONS)),
        **extra,
    )


def _invoke(runner, client, *args: str):
    with patch(
        "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
    ):
        return runner.invoke(app, ["ingest", "suggestions", *args, "-w", "ws1"])


def test_suggestions_refresh_wait_and_list_numbered(cfg, runner):
    refreshing = STATUS.model_copy(
        update={
            "suggestions": IngestSuggestionCounts(
                rules=IngestSuggestionStageCounts(high=1, low=1), refreshing=True
            )
        }
    )
    client = _suggestions_client()
    client.ingest_status = MagicMock(side_effect=[refreshing, STATUS])
    with patch("honcho_cli.commands.ingest.REFRESH_POLL_SECONDS", 0):
        result = _invoke(runner, client, "--json")

    assert result.exit_code == 0, result.stderr
    client.ingest_refresh_suggestions.assert_called_once()
    assert client.ingest_status.call_count == 2
    assert [s["id"] for s in json.loads(result.stdout)] == ["sg1", "sg2"]

    # The numbers name the listed suggestions.
    accept = MagicMock(
        return_value=IngestSuggestionAccepted(suggestion=SUGGESTIONS[1], link=None)
    )
    result = _invoke(runner, _suggestions_client(ingest_accept_suggestion=accept),
                     "accept", "2")  # fmt: skip
    assert result.exit_code == 0, result.stderr
    accept.assert_called_once_with("sg2", keep=None)


def test_suggestions_without_refresh_show_the_label_and_evidence(cfg, runner):
    client = _suggestions_client()
    result = _invoke(runner, client, "--no-refresh", "--only", "rules:high")

    assert result.exit_code == 0, result.stderr
    client.ingest_refresh_suggestions.assert_not_called()
    kwargs = client.ingest_suggestions.call_args.kwargs
    assert (kwargs["stage"], kwargs["confidence"]) == ("rules", "high")
    # Each suggestion carries its label, as `accept` takes it.
    assert [s["label"] for s in json.loads(result.stdout)] == [
        "rules:high",
        "rules:low",
    ]
    assert "alexdev on github as its own" in result.stdout


def test_the_suggestions_table_shows_a_status_column_for_all(cfg, capfd):
    from honcho_cli.commands.ingest import _print_suggestions
    from honcho_cli.output import stdout_console

    found = [_suggestion(1), _suggestion(2, status="dismissed")]
    with stdout_console.capture() as shown:
        _print_suggestions(found, 2, show_status=True)
    assert "status" in shown.get()
    assert "dismissed" in shown.get()
    # The hint for a dismissed pair goes to stderr, and may wrap.
    assert "honcho ingest link" in " ".join(capfd.readouterr().err.split())

    with stdout_console.capture() as plain:
        _print_suggestions(found, 2)
    assert "status" not in plain.get()


def test_the_suggestions_table_shows_who_accepting_keeps(cfg):
    from honcho_cli.commands.ingest import _print_suggestions
    from honcho_cli.output import stdout_console

    with stdout_console.capture() as shown:
        _print_suggestions([_suggestion(1, keeps="alex-1")], 1)
    lines = shown.get().splitlines()
    assert "keeps" in next(line for line in lines if "about" in line)
    assert "alex-1" in next(line for line in lines if "rules:high" in line)


def test_an_unknown_label_is_refused(cfg, runner):
    result = _invoke(runner, _suggestions_client(), "--no-refresh", "--only", "high")
    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "INVALID_ARGUMENT"

    result = _invoke(runner, _suggestions_client(), "accept", "rules:medium")
    assert result.exit_code == 1
    assert "rules:high, rules:low" in json.loads(result.stderr)["error"]["message"]


def test_accept_by_label_resets_once_then_links_each(cfg, runner):
    from honcho.api_types import IngestLinkResponse, IngestResetResponse

    calls: list[str] = []
    done = STATUS.model_copy(update={"sessions_being_deleted": 0})

    def accept(suggestion_id: str, keep=None):
        calls.append(f"accept {suggestion_id}")
        return IngestSuggestionAccepted(
            suggestion=SUGGESTIONS[0],
            link=IngestLinkResponse(
                peer_id="alex-1", merged=["alexdev-1"], accounts=[]
            ),
        )

    client = _suggestions_client(
        ingest_reset=MagicMock(
            side_effect=lambda: (
                calls.append("reset") or IngestResetResponse(sessions=["s"])
            )
        ),
        ingest_accept_suggestion=MagicMock(side_effect=accept),
    )
    client.ingest_status = MagicMock(return_value=done)
    client.ingest_suggestions = MagicMock(
        return_value=_Page([SUGGESTIONS[0], _suggestion(3, linked=True)])
    )
    result = _invoke(runner, client, "accept", "rules:high", "--reset", "--yes")

    assert result.exit_code == 0, result.stderr
    kwargs = client.ingest_suggestions.call_args.kwargs
    assert (kwargs["status"], kwargs["stage"], kwargs["confidence"]) == (
        "open",
        "rules",
        "high",
    )
    # Already one person: nothing to accept for it.
    assert calls == ["reset", "accept sg1"]


def test_accept_mixes_numbers_and_labels_once_each(cfg, runner):
    accept = MagicMock(
        return_value=IngestSuggestionAccepted(suggestion=SUGGESTIONS[0], link=None)
    )
    client = _suggestions_client(ingest_accept_suggestion=accept)
    client.ingest_suggestions = MagicMock(return_value=_Page([SUGGESTIONS[0]]))
    result = _invoke(runner, client, "accept", "sg2", "rules:high", "sg1", "--json")

    assert result.exit_code == 0, result.stderr
    assert [c.args[0] for c in accept.call_args_list] == ["sg2", "sg1"]


def test_nothing_to_accept_names_the_label(cfg, runner):
    client = _suggestions_client()
    client.ingest_suggestions = MagicMock(return_value=_Page([]))
    result = _invoke(runner, client, "accept", "rules:low")

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "NOTHING_TO_ACCEPT"
    assert "rules:low" in error["message"]


def test_a_refused_accept_is_reported_and_fails(cfg, runner):
    refused = MagicMock(side_effect=ConflictError("Reset the import first."))
    result = _invoke(
        runner, _suggestions_client(ingest_accept_suggestion=refused),
        "accept", "sg1", "--json",
    )  # fmt: skip

    assert result.exit_code == 1
    assert json.loads(result.stdout)["failed"][0]["suggestion"] == "sg1"


def test_accept_needs_a_suggestion_and_keep_needs_exactly_one(cfg, runner):
    assert _invoke(runner, _suggestions_client(), "accept").exit_code == 1
    result = _invoke(
        runner, _suggestions_client(), "accept", "sg1", "sg2", "--keep", "x"
    )
    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "INVALID_ARGUMENT"
    result = _invoke(
        runner, _suggestions_client(), "accept", "rules:high", "--keep", "x"
    )
    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "INVALID_ARGUMENT"


def test_dismiss_by_id(cfg, runner):
    dismiss = MagicMock(
        return_value=SUGGESTIONS[0].model_copy(update={"status": "dismissed"})
    )
    result = _invoke(runner, _suggestions_client(ingest_dismiss_suggestion=dismiss),
                     "dismiss", "sg1")  # fmt: skip

    assert result.exit_code == 0, result.stderr
    dismiss.assert_called_once_with("sg1")


def test_a_batch_reports_what_was_done_before_a_failure(cfg, runner):
    def accept(suggestion_id: str, keep=None):
        if suggestion_id == "sg2":
            raise RuntimeError("server error")
        return IngestSuggestionAccepted(suggestion=SUGGESTIONS[0], link=None)

    client = _suggestions_client(ingest_accept_suggestion=MagicMock(side_effect=accept))
    result = _invoke(runner, client, "accept", "sg1", "sg2", "--json")
    assert result.exit_code == 1
    body = json.loads(result.stdout)
    assert [a["suggestion"]["id"] for a in body["accepted"]] == ["sg1"]
    assert body["failed"][0]["suggestion"] == "sg2"

    def dismiss(suggestion_id: str):
        if suggestion_id == "sg2":
            raise ConflictError("was accepted")
        return SUGGESTIONS[0].model_copy(update={"status": "dismissed"})

    client = _suggestions_client(
        ingest_dismiss_suggestion=MagicMock(side_effect=dismiss)
    )
    result = _invoke(runner, client, "dismiss", "sg1", "sg2", "--json")
    assert result.exit_code == 1
    body = json.loads(result.stdout)
    assert [d["id"] for d in body["dismissed"]] == ["sg1"]
    assert body["failed"][0]["suggestion"] == "sg2"


def test_a_workspace_given_before_the_subcommand_applies_to_it(cfg, runner):
    # `-w` before `accept` or `dismiss` names the workspace they act on.
    from honcho_cli.common import get_flag_overrides

    seen: list[str | None] = []
    dismiss = MagicMock(
        return_value=SUGGESTIONS[0].model_copy(update={"status": "dismissed"})
    )
    client = _suggestions_client(ingest_dismiss_suggestion=dismiss)

    def get_client():
        seen.append(get_flag_overrides()["workspace"])
        return client, _config()

    with patch("honcho_cli.commands.ingest.get_client", side_effect=get_client):
        result = runner.invoke(
            app, ["ingest", "suggestions", "-w", "target", "dismiss", "sg1"]
        )

    assert result.exit_code == 0, result.stderr
    assert seen == ["target"]
    dismiss.assert_called_once_with("sg1")


def _bot_suggestion(**changes) -> IngestSuggestion:
    data = {
        "id": "sgb", "kind": "bot", "confidence": "high", "score": 2.0,
        "status": "open", "linked": False, "excluded": False,
        "accounts": [
            {"source": "discord", "source_instance": "g1", "id": "b1",
             "display_name": "Deploy Bot", "handle": "deploy_bot",
             "peer_id": "deploy-bot", "records": 12},
        ],
        "evidence": [
            {"signal": "bot_name", "level": "medium",
             "detail": "its name says it's automated: bot"},
        ],
        "stage": "rules",
        "refreshed_at": "2026-11-30T20:00:00Z",
    }  # fmt: skip
    data.update(changes)
    return IngestSuggestion.model_validate(data)


def _noisy_suggestion(**changes) -> IngestSuggestion:
    return _bot_suggestion(
        id="sgn",
        kind="noisy_session",
        confidence="low",
        accounts=[],
        session=IngestSuggestionSession(
            session_id="alerts-1", display_name="#alerts", records=40
        ),
        evidence=[
            {
                "signal": "mostly_bots",
                "level": "medium",
                "detail": "36 of its 40 records come from bots",
            },
        ],  # fmt: skip
        **changes,
    )


def test_suggestions_show_bots_and_noisy_sessions_and_filter_by_kind(
    cfg, runner, monkeypatch
):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client = _suggestions_client()
    client.ingest_suggestions = MagicMock(
        return_value=_Page([SUGGESTIONS[0], _bot_suggestion(), _noisy_suggestion()])
    )
    result = _invoke(runner, client, "--no-refresh", "--kind", "bot")

    assert result.exit_code == 0, result.stderr
    assert client.ingest_suggestions.call_args.kwargs["kind"] == "bot"
    # The table folds long cells: check the words, not whole lines.
    for words in ("Deploy Bot", "(deploy_bot)", "#alerts", "(40", "noisy", "bot"):
        assert words in result.stdout

    result = _invoke(runner, _suggestions_client(), "--no-refresh", "--kind", "bots")
    assert result.exit_code == 1
    assert "same_peer, bot, noisy_session" in " ".join(result.stderr.split())


def test_a_label_accepts_same_peer_only_unless_kind_says_otherwise(cfg, runner):
    accept = MagicMock(
        return_value=IngestSuggestionAccepted(suggestion=_bot_suggestion(), link=None)
    )
    client = _suggestions_client(ingest_accept_suggestion=accept)
    client.ingest_suggestions = MagicMock(return_value=_Page([SUGGESTIONS[0]]))
    result = _invoke(runner, client, "accept", "rules:high", "--json")

    assert result.exit_code == 0, result.stderr
    assert client.ingest_suggestions.call_args.kwargs["kind"] == "same_peer"

    # With --kind bot, a bot already excluded by hand is left alone.
    client.ingest_suggestions = MagicMock(
        return_value=_Page(
            [_bot_suggestion(), _bot_suggestion(id="sgx", excluded=True)]
        )
    )
    accept.reset_mock()
    result = _invoke(runner, client, "accept", "rules:high", "--kind", "bot", "--json")

    assert result.exit_code == 0, result.stderr
    assert client.ingest_suggestions.call_args.kwargs["kind"] == "bot"
    assert [c.args[0] for c in accept.call_args_list] == ["sgb"]


def test_accepting_a_bot_says_it_is_not_modeled(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    accept = MagicMock(
        return_value=IngestSuggestionAccepted(
            suggestion=_bot_suggestion(status="accepted", excluded=True), link=None
        )
    )
    result = _invoke(
        runner, _suggestions_client(ingest_accept_suggestion=accept), "accept", "sgb"
    )

    assert result.exit_code == 0, result.stderr
    assert "Not modeled: discord Deploy Bot (deploy_bot)" in " ".join(
        result.stdout.split()
    )
    assert "ingest import` again" not in result.stderr


def test_status_counts_open_suggestions_by_kind(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    counted = STATUS.model_copy(
        update={
            "suggestions": IngestSuggestionCounts(
                rules=IngestSuggestionStageCounts(high=1, low=1),
                bots=IngestSuggestionStageCounts(high=1),
                noisy_sessions=IngestSuggestionStageCounts(low=2),
            )
        }
    )
    client = _review_client()
    client.ingest_status = MagicMock(return_value=counted)
    result = _status(runner, client)

    assert result.exit_code == 0, result.stderr
    assert (
        "Open suggestions: 2 same peer (1 high) · 1 bot (1 high) · 2 noisy"
        + " session (0 high)"
    ) in " ".join(result.stdout.split())


# --- the dry run: links move stored records, undo, the decision log ----------------


def test_a_link_in_the_dry_run_says_the_records_moved(cfg, runner, capfd):
    from honcho.api_types import IngestLinkResponse

    link = MagicMock(
        return_value=IngestLinkResponse(
            peer_id="jess-1", merged=["stats-1"], accounts=PEOPLE[0].accounts,
            moved_records=3, sessions=["s1"],
        )
    )  # fmt: skip
    with (
        patch(
            "honcho_cli.commands.ingest.get_client",
            return_value=(_review_client(ingest_link=link), _config()),
        ),
        patch("honcho_cli.commands.ingest.use_json", return_value=False),
    ):
        result = runner.invoke(
            app, ["ingest", "link", "jess-1", "stats-1", "-w", "ws1"]
        )

    assert result.exit_code == 0, result.stderr
    said = " ".join((result.stderr + capfd.readouterr().err).split())
    assert "Moved 3 stored records" in said
    # Nothing to import again: the records already moved.
    assert "import` again" not in said


def test_undo_takes_back_each_suggestion(cfg, runner):
    from honcho.api_types import IngestSuggestionUndone, IngestUnlinkResponse

    undo = MagicMock(
        side_effect=[
            IngestSuggestionUndone(
                suggestion=_suggestion(1, status="dismissed"),
                unlinked=[
                    IngestUnlinkResponse(
                        peer_id="alexdev-1",
                        account=PEOPLE[0].accounts[0],
                        moved_records=1,
                        sessions=["s1"],
                    )
                ],
            ),  # fmt: skip
            ConflictError(
                "Undo takes back only a link made before anything is derived."
            ),
        ]
    )
    client = _suggestions_client(ingest_undo_suggestion=undo)
    result = _invoke(runner, client, "undo", "sg1", "sg2", "--json")

    assert result.exit_code == 1
    assert [c.args[0] for c in undo.call_args_list] == ["sg1", "sg2"]
    shown = json.loads(result.stdout)
    assert shown["undone"][0]["unlinked"][0]["moved_records"] == 1
    assert shown["failed"][0]["suggestion"] == "sg2"
    assert "before anything is derived" in shown["failed"][0]["reason"]


def test_suggestions_list_the_ones_the_organizer_applied(cfg, runner):
    client = _suggestions_client()
    result = _invoke(runner, client, "--no-refresh", "--status", "applied")

    assert result.exit_code == 0, result.stderr
    assert client.ingest_suggestions.call_args.kwargs["status"] == "applied"


def test_the_suggestions_table_says_how_to_undo_an_applied_link(cfg, capfd):
    from honcho_cli.commands.ingest import _print_suggestions
    from honcho_cli.output import stdout_console

    with stdout_console.capture():
        _print_suggestions([_suggestion(1, status="applied")], 1, show_status=True)
    said = " ".join(capfd.readouterr().err.split())
    assert "honcho ingest suggestions undo N" in said
    # An applied link needs no accepting to take effect.
    assert "--reset" not in said


def _decision(**changes):
    from honcho.api_types import IngestDecision

    data = {
        "id": "d1",
        "suggestion_id": "sg1",
        "kind": "same_peer",
        "action": "applied",
        "actor": "organizer",
        "peer_id": "alex-1",
        "merged": ["alexdev-1"],
        "accounts": SUGGESTIONS[0].model_dump(mode="json")["accounts"],
        "confidence": "high",
        "score": 2.0,
        "stage": "rules",
        "evidence": SUGGESTIONS[0].model_dump(mode="json")["evidence"],
        "organizer_tokens": 0,
        "moved_records": 1,
        "created_at": "2026-12-03T10:00:00Z",
    }
    data.update(changes)
    return IngestDecision.model_validate(data)


def test_decisions_list_the_log_for_a_person(cfg, runner):
    decisions = MagicMock(return_value=_Page([_decision()]))
    client = _review_client(ingest_decisions=decisions)

    def run(*args: str):
        with patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ):
            return runner.invoke(app, ["ingest", "decisions", *args, "-w", "ws1"])

    result = run("--json")
    assert result.exit_code == 0, result.stderr
    assert [d["action"] for d in json.loads(result.stdout)] == ["applied"]
    assert decisions.call_args.kwargs["peer"] is None

    # A listed person resolves by display name.
    assert run("--peer", "Jessica", "--json").exit_code == 0
    assert decisions.call_args.kwargs["peer"] == "jess-1"
    # A person merged away is no longer listed; their ID is taken as it is.
    assert run("--peer", "alexdev-1", "--json").exit_code == 0
    assert decisions.call_args.kwargs["peer"] == "alexdev-1"


def test_the_decisions_table_says_who_did_what(cfg, runner, monkeypatch):
    from honcho_cli.output import stdout_console

    monkeypatch.setattr(stdout_console, "_width", 250)

    client = _review_client(
        ingest_decisions=MagicMock(
            return_value=_Page(
                [_decision(action="undone", actor="person"), _decision()]
            )
        )
    )
    with (
        patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ),
        patch("honcho_cli.commands.ingest.use_json", return_value=False),
        stdout_console.capture() as shown,
    ):
        result = runner.invoke(app, ["ingest", "decisions", "-w", "ws1"])

    assert result.exit_code == 0, result.stderr
    text = " ".join(shown.get().split())
    assert "organizer" in text and "person" in text
    assert "back to alexdev-1" in text
    assert "gives alexdev on github as its own" in text


def test_decisions_for_a_record_pass_its_id(cfg, runner):
    decisions = MagicMock(return_value=_Page([_decision()]))
    client = _review_client(ingest_decisions=decisions)
    with patch(
        "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
    ):
        result = runner.invoke(
            app, ["ingest", "decisions", "--record", "rec-1", "--json", "-w", "ws1"]
        )

    assert result.exit_code == 0, result.stderr
    assert decisions.call_args.kwargs["record_id"] == "rec-1"
    assert decisions.call_args.kwargs["peer"] is None


def test_a_dropped_link_reads_as_given_back(cfg, runner, monkeypatch):
    from honcho_cli.output import stdout_console

    monkeypatch.setattr(stdout_console, "_width", 250)
    talk = {
        "signal": "conflict",
        "level": "strong",
        "detail": "the two accounts talk to each other",
    }
    dropped = _decision(action="dropped", confidence="low", evidence=[talk])
    client = _review_client(ingest_decisions=MagicMock(return_value=_Page([dropped])))
    with (
        patch(
            "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
        ),
        patch("honcho_cli.commands.ingest.use_json", return_value=False),
        stdout_console.capture() as shown,
    ):
        result = runner.invoke(app, ["ingest", "decisions", "-w", "ws1"])

    assert result.exit_code == 0, result.stderr
    text = " ".join(shown.get().split())
    assert "dropped (rules:low)" in text
    assert "back to alexdev-1" in text
    assert "the two accounts talk to each other" in text


def test_decisions_for_an_unknown_record_say_the_record_is_missing(cfg, runner):
    decisions = MagicMock(side_effect=NotFoundError("Record rec-9 not found"))
    client = _review_client(ingest_decisions=decisions)
    with patch(
        "honcho_cli.commands.ingest.get_client", return_value=(client, _config())
    ):
        result = runner.invoke(
            app, ["ingest", "decisions", "--record", "rec-9", "--json", "-w", "ws1"]
        )

    assert result.exit_code == 1
    error = json.loads(result.stdout or result.stderr)["error"]
    assert error["code"] == "RECORD_NOT_FOUND"
    assert error["details"]["record"] == "rec-9"


def test_release_resolves_people(cfg, runner):
    from honcho.api_types import IngestHoldResult

    assert _status(runner, _review_client()).exit_code == 0
    release = MagicMock(return_value=IngestHoldResult(peers=["alex-1"], records=4))
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_review_client(ingest_release=release), _config()),
    ):
        result = runner.invoke(app, ["ingest", "release", "2", "-w", "ws1"])

    assert result.exit_code == 0, result.stderr
    release.assert_called_once_with(["alex-1"])
    assert json.loads(result.stdout) == {"peers": ["alex-1"], "records": 4}


def test_discard_resolves_people(cfg, runner):
    from honcho.api_types import IngestHoldResult

    discard = MagicMock(return_value=IngestHoldResult(peers=["stats-1"], records=3))
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_review_client(ingest_discard=discard), _config()),
    ):
        result = runner.invoke(app, ["ingest", "discard", "Usage Stats", "-w", "ws1"])

    assert result.exit_code == 0, result.stderr
    discard.assert_called_once_with(["stats-1"])


def test_a_refused_release_says_why(cfg, runner):
    release = MagicMock(side_effect=ConflictError("Nothing is held for jess-1"))
    with patch(
        "honcho_cli.commands.ingest.get_client",
        return_value=(_review_client(ingest_release=release), _config()),
    ):
        result = runner.invoke(app, ["ingest", "release", "jess-1", "-w", "ws1"])

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "RELEASE_REFUSED"
    assert "Nothing is held" in error["message"]


# --- what's left to review: held peers, already-linked suggestions -------------


def _held_status_client() -> tuple[MagicMock, IngestPeer]:
    held_since = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=25)
    sam = IngestPeer(
        peer_id="sam-9",
        display_name="Sam",
        accounts=[
            IngestAccount(
                source="slack", source_instance="T1", id="U9", display_name="Sam"
            )
        ],
        messages=0,
        held=3,
        held_since=held_since,
        modeled=True,
    )
    held = STATUS.model_copy(
        update={
            "records": IngestRecordCounts(deferred=0, pending=0, queued=10, held=3),
            "peers_held": 1,
            "held_tokens": 120,
        }
    )

    def peers(**kwargs: Any):
        return iter([sam] if kwargs.get("held") else PEOPLE)

    client = _review_client(
        ingest_status=MagicMock(return_value=held),
        ingest_peers=MagicMock(side_effect=peers),
    )
    return client, sam


def test_status_lists_the_held_peers_with_what_to_do(cfg, runner, monkeypatch):
    monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
    client, _ = _held_status_client()

    result = _status(runner, client)

    assert result.exit_code == 0, result.stderr
    out = " ".join(result.stdout.split())
    assert "Held for review (1)" in out
    assert "sam-9" in out
    assert "slack Sam" in out
    assert "held 25 min ago" in out
    assert "honcho ingest release" in out
    assert "honcho ingest link <peer> <held peer>" in out
    assert "honcho ingest discard" in out
    assert any(c.kwargs.get("held") for c in client.ingest_peers.call_args_list)


def test_status_json_carries_the_held_peers(cfg, runner):
    client, _ = _held_status_client()

    result = _status(runner, client)

    assert result.exit_code == 0, result.stderr
    [held] = json.loads(result.stdout)["held_peers"]
    assert (held["peer_id"], held["held"]) == ("sam-9", 3)


def test_status_asks_for_held_peers_only_when_some_are_held(cfg, runner):
    client = _review_client()

    result = _status(runner, client)

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["held_peers"] == []
    assert not any(c.kwargs.get("held") for c in client.ingest_peers.call_args_list)


def test_suggestions_can_include_the_already_linked_ones(cfg, runner):
    client = _suggestions_client()

    result = _invoke(runner, client, "--no-refresh", "--include-linked", "--json")

    assert result.exit_code == 0, result.stderr
    assert client.ingest_suggestions.call_args.kwargs["include_linked"] is True
    result = _invoke(runner, client, "--no-refresh", "--json")
    assert client.ingest_suggestions.call_args.kwargs["include_linked"] is False
