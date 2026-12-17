"""Regression tests for Honcho startup fail-open behavior."""

# Each loop iteration defines fakes that close over that iteration's lists and
# uses them before the next one starts, which is what these tests intend.
# ruff: noqa: B023

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest
from hermes_plugin_honcho import HonchoMemoryProvider


class _FakeHonchoConfig(SimpleNamespace):
    raw: dict = {}
    host: str = "hermes"

    def resolve_session_name(self, **kwargs):
        return "test-session"


def _configured_config() -> _FakeHonchoConfig:
    return _FakeHonchoConfig(
        enabled=True, api_key=None, base_url="http://127.0.0.1:8000", timeout=None
    )


def test_stalled_init_only_delays_first_turn_prefetch(monkeypatch):
    """A stalled session init may bound-wait on turn 1 only; every later
    prefetch must keep the fail-open contract and return immediately."""
    provider = HonchoMemoryProvider()
    cfg = _configured_config()
    release = threading.Event()

    monkeypatch.setattr(
        "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
        lambda: cfg,
    )

    def stalled_session_init(self, cfg, session_id, **kwargs):
        release.wait(timeout=10)

    monkeypatch.setattr(HonchoMemoryProvider, "_do_session_init", stalled_session_init)
    provider.initialize("session-1", platform="cli")
    provider._FIRST_TURN_BASE_TIMEOUT = 1.0

    try:
        provider._turn_count = 1
        start = time.perf_counter()
        assert provider.prefetch("first question") == ""
        assert time.perf_counter() - start >= 0.5  # turn 1 waited (bounded)

        for turn in (2, 3, 4):
            provider._turn_count = turn
            start = time.perf_counter()
            assert provider.prefetch("follow-up question") == ""
            assert time.perf_counter() - start < 0.4  # fail-open, no wait
    finally:
        release.set()
        init_thread = getattr(provider, "_init_thread", None)
        if init_thread:
            init_thread.join(timeout=1)


def test_honcho_background_init_rechecks_state_after_lock_race():
    """Startup should not spawn/crash if init completes while waiting for lock."""
    provider = HonchoMemoryProvider()
    provider._config = _configured_config()
    provider._lazy_init_kwargs = {"platform": "cli"}
    provider._lazy_init_session_id = "session-1"

    class RacingLock:
        def __enter__(self):
            provider._session_initialized = True
            provider._lazy_init_kwargs = None
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    provider._init_lock = RacingLock()

    provider._start_session_init_background()

    assert provider._init_thread is None
    assert provider._session_initialized is True


def test_first_turn_prefetch_waits_for_init_within_a_bound():
    """Turn 1 waits for session init, then briefly for a dialectic, and never past those bounds."""
    provider = HonchoMemoryProvider()
    cfg = _configured_config()
    release_dialectic = threading.Event()

    class SlowManager:
        def dialectic_query(self, *args, **kwargs):
            release_dialectic.wait(timeout=5)
            return "late"

    def finish_init():
        time.sleep(0.3)
        provider._manager = SlowManager()
        provider._session_initialized = True

    provider._config = cfg
    provider._session_key = "test-session"
    provider._turn_count = 1
    provider._FIRST_TURN_BASE_TIMEOUT, provider._FIRST_TURN_DIALECTIC_CAP = 0.5, 0.2
    provider._init_thread = threading.Thread(target=finish_init, daemon=True)
    provider._init_thread.start()

    try:
        started = time.perf_counter()
        assert provider.prefetch("what do you know about me?") == ""
        elapsed = time.perf_counter() - started
        # Lower bound proves the wait for init happened; the loose upper bound proves it didn't hang.
        assert 0.25 <= elapsed < 2.0
    finally:
        release_dialectic.set()
        provider._init_thread.join(timeout=10)
        if provider._prefetch_thread:
            provider._prefetch_thread.join(timeout=10)


def _start_blocked_init(monkeypatch, provider, release_card, written):
    """initialize() with a session init that stops in its card fetch until ``release_card`` is set. Writes
    land in ``written``."""
    cfg = _configured_config()
    card_started = threading.Event()

    class StartupManager:
        def __init__(self, *args, **kwargs):
            pass

        def get_or_create(self, session_key, **kwargs):
            return SimpleNamespace(
                add_message=lambda role, content, **kw: written.append((role, content))
            )

        def get_peer_card(self, session_key):
            card_started.set()
            release_card.wait(timeout=10)
            return []

        def dialectic_query(self, *args, **kwargs):
            return ""

        def resolve_author_peer_id(self, *args, **kwargs):
            return None

        def save(self, session):
            pass

        def create_conclusion(self, session_key, content):
            written.append(("conclusion", content))

    monkeypatch.setattr(
        "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
        lambda: cfg,
    )
    monkeypatch.setattr(
        "hermes_plugin_honcho.client.get_honcho_client", lambda cfg: object()
    )
    monkeypatch.setattr(
        "hermes_plugin_honcho.session.HonchoSessionManager", StartupManager
    )
    provider.initialize("session-1", platform="cli")
    assert card_started.wait(timeout=2)
    assert provider._manager is not None
    assert provider._session_initialized is False


def _finish(provider, release_card):
    release_card.set()
    for thread in (
        provider._init_thread,
        provider._sync_thread,
        provider._memwrite_thread,
        provider._prefetch_thread,
    ):
        if thread is not None:
            thread.join(timeout=5)


def test_honcho_sync_turn_saves_a_turn_that_ends_during_session_init(monkeypatch):
    """A turn that ends while session init runs waits for it on Hermes' memory worker, writes nothing
    before init is done, and is saved once it is (#1729)."""
    provider, release_card, written = HonchoMemoryProvider(), threading.Event(), []
    _start_blocked_init(monkeypatch, provider, release_card, written)
    try:
        worker = threading.Thread(target=provider.sync_turn, args=("hello", "world"))
        worker.start()
        worker.join(timeout=0.3)
        assert worker.is_alive()
        assert written == []

        release_card.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
        provider._sync_thread.join(timeout=5)
        assert written == [("user", "hello"), ("assistant", "world")]
    finally:
        _finish(provider, release_card)


def test_honcho_sync_turn_gives_up_on_a_session_init_that_outlasts_the_wait(
    monkeypatch, caplog
):
    """The wait is bounded below Hermes' 30 s stall limit; a turn it outlasts is dropped with a warning."""
    monkeypatch.setattr("hermes_plugin_honcho._INIT_WRITE_WAIT_S", 0.2)
    provider, release_card, written = HonchoMemoryProvider(), threading.Event(), []
    _start_blocked_init(monkeypatch, provider, release_card, written)
    try:
        provider.sync_turn("hello", "world")
        assert provider._sync_thread is None
        assert "still running" in caplog.text
    finally:
        _finish(provider, release_card)
    assert written == []


def test_honcho_on_memory_write_during_session_init_is_mirrored_after_it(
    monkeypatch,
):
    """The memory tool runs on the agent's thread, so the mirror waits for init in its own thread (#1729)."""
    provider, release_card, written = HonchoMemoryProvider(), threading.Event(), []
    _start_blocked_init(monkeypatch, provider, release_card, written)
    try:
        provider.on_memory_write("add", "user", "prefers short answers")
        assert written == []
        release_card.set()
        provider._memwrite_thread.join(timeout=5)
        assert written == [("conclusion", "prefers short answers")]
    finally:
        _finish(provider, release_card)


def test_honcho_system_prompt_gives_the_directives_while_background_init_runs(
    monkeypatch,
):
    """The directives do not need a completed network session; only the card does, and its wait is bounded."""
    provider = HonchoMemoryProvider()
    cfg = _configured_config()
    release = threading.Event()

    monkeypatch.setattr(
        "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
        lambda: cfg,
    )

    def slow_session_init(self, cfg, session_id, **kwargs):
        release.wait(timeout=5)
        self._session_initialized = True

    monkeypatch.setattr(HonchoMemoryProvider, "_do_session_init", slow_session_init)

    provider.initialize("session-1", platform="cli")
    provider._FIRST_TURN_BASE_TIMEOUT = 0.1
    try:
        prompt = provider.system_prompt_block()
        assert "Honcho Memory" in prompt
        assert "honcho_chat" in prompt and "User profile" not in prompt
    finally:
        release.set()
        init_thread = getattr(provider, "_init_thread", None)
        if init_thread:
            init_thread.join(timeout=1)


def test_honcho_failed_init_does_not_leave_ready_manager(monkeypatch):
    """Failed startup must not leave hooks seeing a ready session."""
    provider = HonchoMemoryProvider()
    cfg = _configured_config()

    monkeypatch.setattr(
        "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
        lambda: cfg,
    )

    def failing_session_init(self, cfg, session_id, **kwargs):
        self._manager = SimpleNamespace()
        self._session_key = "test-session"
        raise RuntimeError("boom")

    monkeypatch.setattr(HonchoMemoryProvider, "_do_session_init", failing_session_init)

    provider.initialize("session-1", platform="cli")
    provider._init_thread.join(timeout=5)
    assert provider._session_initialized is False
    assert provider._manager is None

    retries = []
    provider._start_session_init_background = lambda *a, **k: retries.append(1)
    provider.sync_turn("hello", "world")
    provider.on_memory_write("add", "user", "prefers safe Honcho startup")

    assert provider._sync_thread is None and provider._memwrite_thread is None
    assert retries  # writes retry init in the background instead of writing

    result = json.loads(provider.handle_tool_call("honcho_profile", {"peer": "user"}))
    assert "could not be initialized" in result["error"]
    assert provider._manager is None


def _init_with_unresolved_peer(
    monkeypatch, cfg, platform: str = "cli"
) -> tuple[HonchoMemoryProvider, list[int]]:
    """Provider whose session init fails because no user peer can be named. Returns the attempt log."""
    from hermes_plugin_honcho.session_peers import HonchoPeerUnresolvedError

    provider = HonchoMemoryProvider()
    monkeypatch.setattr(
        "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config", lambda: cfg
    )
    attempts: list[int] = []

    def no_peer(self, cfg, session_id, **kwargs):
        attempts.append(1)
        raise HonchoPeerUnresolvedError(
            "Honcho has no user peer for session 'x': honcho.json declares no peerName."
        )

    monkeypatch.setattr(HonchoMemoryProvider, "_do_session_init", no_peer)
    provider.initialize("session-1", platform=platform)
    if provider._init_thread:
        provider._init_thread.join(timeout=5)
    return provider, attempts


@pytest.mark.parametrize(
    "platform, present, absent",
    [
        ("cli", "hermes honcho peer --user", "Do not suggest peerName"),
        ("telegram", "Do not suggest peerName", "hermes honcho peer --user"),
    ],
)
def test_honcho_unresolved_peer_notices_once_and_stops_retrying(
    monkeypatch, platform, present, absent
):
    """No runtime identity and no peerName: memory stays off for the session, the model hears it once, and
    later turns do not re-run init for a config gap that cannot heal (#93326). The notice recommends peerName
    only on a local platform: on a multi-user gateway a shared peerName would merge every human onto one peer."""
    provider, attempts = _init_with_unresolved_peer(
        monkeypatch, _configured_config(), platform=platform
    )

    assert provider._manager is None
    assert provider._can_start_init() is False

    notice = provider.prefetch("what did we decide about the schema?")
    assert "Honcho memory is off" in notice and "peerName" in notice
    assert present in notice and absent not in notice
    assert provider.prefetch("second question") == ""
    provider.sync_turn("hello", "world")
    assert attempts == [1]


@pytest.mark.parametrize(
    "platform, present, absent",
    [
        ("cli", "hermes honcho peer --user", "could not be initialized"),
        ("discord", "supplied no user id", "hermes honcho peer --user"),
    ],
)
def test_honcho_unresolved_peer_tool_error_names_the_fix_for_the_platform(
    monkeypatch, platform, present, absent
):
    cfg = _configured_config()
    provider, _ = _init_with_unresolved_peer(monkeypatch, cfg, platform=platform)

    result = json.loads(provider.handle_tool_call("honcho_profile", {"peer": "user"}))

    assert "peerName" in result["error"]
    assert present in result["error"] and absent not in result["error"]


# ---------------------------------------------------------------------------
# Write-containment regression tests
# ---------------------------------------------------------------------------


def _recording_provider():
    """A ready provider whose manager records every written message as (role, content)."""
    provider = HonchoMemoryProvider()
    messages = []

    class Manager:
        def get_or_create(self, session_key, **kwargs):
            return SimpleNamespace(
                add_message=lambda role, content, **kw: messages.append((role, content))
            )

        def resolve_author_peer_id(self, *args, **kwargs):
            return None

        def save(self, session):
            pass

    provider._config = _configured_config()
    provider._manager = Manager()
    provider._session_key = "test-session"
    provider._session_initialized = True
    return provider, messages


def _sync(provider, user_content, reply="assistant reply"):
    provider.sync_turn(user_content, reply)
    if provider._sync_thread is not None:
        provider._sync_thread.join(timeout=5)


def test_honcho_sync_turn_keeps_only_the_reply_of_anchored_gateway_notifications():
    """Known bracketed gateway wrappers must not become user messages; the agent's reply is still saved."""
    wrappers = (
        "[ASYNC DELEGATION BATCH COMPLETE — deleg_1]\nworker results follow",
        "[ASYNC DELEGATION COMPLETE — deleg_2]",
        "[CONTEXT COMPACTION — REFERENCE ONLY]\nsummary follows",
        "[CONTEXT COMPACTION - REFERENCE ONLY]",
        "[CONTEXT COMPACTION]",
        "[PRIOR CONTEXT — for reference only; not a new message]",
        "[Your active task list was preserved across context compression]",
        "[CONTEXT SUMMARY]: previous context",
        '[IMPORTANT: Background process 12 matched watch pattern "foo"\nCommand: x',
        "[Heartbeat — recurring instruction, fires every 30m]\nCheck the inbox",
        "A background fan-out of 3 subagent(s) you dispatched earlier has finished.",
        "A background subagent you dispatched earlier has finished. You may have moved on.",
    )

    for wrapper in wrappers:
        provider, messages = _recording_provider()
        _sync(provider, wrapper)
        assert messages == [("assistant", "assistant reply")], wrapper[:60]


def _hermes_notices() -> list[str]:
    """What Hermes v1.0.5 itself puts in the user slot for background processes and async delegations."""
    from agent.completion_notices.rendering import (
        ProcessNotificationBatch,
        format_process_notification,
    )

    proc = {"session_id": "proc_9a7d7da8014a", "command": "make test"}
    process_events = [
        {**proc, "type": "completion", "exit_code": 0, "output": "12 passed"},
        {**proc, "type": "watch_match", "pattern": "ERROR", "output": "ERROR: x"},
        {**proc, "type": "heartbeat", "seq": 2, "elapsed": 120, "interval": 60},
        {
            "type": "watch_disabled",
            "message": "Watch patterns disabled for process proc_9a7d7da8014a — too many matches. ",
        },
        {
            "type": "watch_overflow_released",
            "message": "Watch-pattern notifications resumed. 3 match event(s) were suppressed.",
        },
    ]
    delegations = [
        {"delegation_id": "deleg_1", "goal": "audit", "summary": "done"},
        {
            "delegation_id": "deleg_2",
            "task_failure_notice": True,
            "goals": ["a", "b"],
            "results": [{"task_index": 0, "error": "boom"}],
        },
    ]
    notices = [format_process_notification(evt) for evt in process_events]
    notices += [
        format_process_notification({"type": "async_delegation", **evt})
        for evt in delegations
    ]
    completions = tuple(
        (evt, format_process_notification(evt))
        for evt in (process_events[0], {**process_events[0], "session_id": "proc_b2"})
    )
    batch = ProcessNotificationBatch(completions).render(
        SimpleNamespace(is_completion_consumed=lambda session_id: False)
    )
    return [*notices, batch]


@pytest.mark.parametrize("sender", ["", "[alice] "], ids=["own", "shared-session"])
def test_honcho_sync_turn_keeps_only_the_reply_of_hermes_process_notices(sender):
    """Background-process and async-delegation notices are Hermes' words, not the user's, also behind the
    "[sender] " label of a shared session (#1530). Built with Hermes' own formatters."""
    for notice in _hermes_notices():
        provider, messages = _recording_provider()
        _sync(provider, sender + notice)
        assert messages == [("assistant", "assistant reply")], notice[:80]


def test_honcho_sync_turn_keeps_only_the_reply_when_hermes_started_the_turn(
    monkeypatch,
):
    """On Hermes v1.0.5 and later, turn_origin() names the turns Hermes started, whatever their text."""
    monkeypatch.setattr(
        "hermes_cli.plugin_session.turn_origin", lambda: "process_notification"
    )
    provider, messages = _recording_provider()
    _sync(provider, "build finished, 12 tests passed")
    assert messages == [("assistant", "assistant reply")]


def test_honcho_sync_turn_keeps_only_the_reply_in_a_kanban_worker(monkeypatch):
    """A Kanban worker's prompt is the dispatcher's, not the user's (#1346)."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_1234abcd")
    provider, messages = _recording_provider()
    _sync(provider, "work kanban task t_1234abcd")
    assert messages == [("assistant", "assistant reply")]


def test_honcho_sync_turn_keeps_a_kanban_prompt_hermes_credits_to_its_dispatcher(
    monkeypatch,
):
    """Hermes v1.0.5 names the dispatcher as a bot author, so its prompt goes to that bot's a2a session."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_1234abcd")
    provider, messages = _recording_provider()
    provider._manager.resolve_author_peer_id = lambda *a, **kw: "kanban-dispatcher"
    provider._manager.assistant_peer_id = lambda: "hermes"
    provider.sync_turn(
        "work kanban task t_1234abcd",
        "assistant reply",
        turn_author={
            "id": "kanban-dispatcher",
            "name": "kanban-dispatcher",
            "is_bot": True,
        },
    )
    provider._sync_thread.join(timeout=5)
    assert messages == [
        ("user", "work kanban task t_1234abcd"),
        ("assistant", "assistant reply"),
    ]


@pytest.mark.parametrize("job_name", ["daily-digest", 'say "hi" daily'])
def test_honcho_sync_turn_keeps_only_the_reply_to_cron_output_in_bot_chat(job_name):
    """Hermes admits a cron job's output into Bot Chat as an inbound turn with no author. It is the
    job's output, not the user's words, so it must not land on the user peer (#1672). Built with
    Hermes' own formatter so a wording change there fails here."""
    from cron.scheduler_delivery import bot_chat_message

    turn = bot_chat_message({"name": job_name}, "3 PRs merged overnight.")
    provider, messages = _recording_provider()
    _sync(provider, turn, "Summary: three PRs merged.")
    assert messages == [("assistant", "Summary: three PRs merged.")], turn[:80]


@pytest.mark.parametrize(
    "harness",
    [
        (
            '[Group chat: "Skill Handoff"] You are @slina, one participant in a group chat '
            "with @dev and the user.\n\nYou (user): hello"
        ),
        (
            '[Discussion: "Skill Handoff"] You are @slina, one participant '
            "with @dev and the user.\n\n"
            "New messages in this thread since your last turn (oldest first):\n"
            "  User (user): hello\n\nRules for this Discussion:\n"
            "- Reply with one conversational message only when you have something new worth adding."
        ),
    ],
    ids=["group-chat", "discussion"],
)
def test_honcho_sync_turn_keeps_only_the_reply_of_a_room_harness(harness):
    """Group-chat and hosted Discussion harnesses must not become user speech; the agent's own message
    in the room is still saved (#1566)."""
    marker = harness.split(":", 1)[0]
    wrappers = (
        harness,
        f"  \n{harness}",
        harness.replace(marker, marker.lower(), 1),
        harness.replace(marker, marker.upper(), 1),
    )

    for wrapper in wrappers:
        provider, messages = _recording_provider()
        _sync(provider, wrapper)
        assert messages == [("assistant", "assistant reply")], wrapper[:60]


def test_honcho_sync_turn_skips_a_hermes_written_turn_with_no_reply():
    provider, messages = _recording_provider()
    provider.sync_turn("[ASYNC DELEGATION COMPLETE — deleg_2]", "  ")
    assert provider._sync_thread is None
    assert messages == []


def test_honcho_sync_turn_does_not_suppress_genuine_user_messages():
    """Genuine user messages that mention gateway terms must still be stored."""
    genuine = (
        "A background process I ran has finished — can you check the output?",
        "A background subagent you dispatched earlier has finished? no wait, I was asking about the report",
        "the async delegation batch complete marker disappeared from my log",
        "CONTEXT COMPACTION happened mid-message and I want to see it",
        "When you see PRIOR CONTEXT, treat it carefully",
        "I want to know about your task list",
        "IMPORTANT: Background process — can you explain what that means?",
        "[IMPORTANT: Background process — what does that mean?]",
        "Can we set up a group chat with the other bots tomorrow?",
        'the log line [Group chat: "Skill Handoff"] showed up mid-sentence in my notes',
        "Can we have a discussion with the other bots tomorrow?",
        'the log line [dIsCuSsIoN: "Skill Handoff"] showed up mid-sentence in my notes',
        "[Discussion] Can you explain how hosted rooms work?",
        "[Cronjob] how do I make a job deliver to Bot Chat?",
        'my [Cronjob "daily-digest" output] looked wrong this morning',
    )

    for msg in genuine:
        provider = HonchoMemoryProvider()
        manager_calls = []
        messages = []
        saved_sessions = []
        session = SimpleNamespace(
            add_message=lambda role, content, **kwargs: messages.append(
                (role, content)
            ),
        )

        class Manager:
            def get_or_create(self, session_key):
                manager_calls.append(session_key)
                return session

            def resolve_author_peer_id(self, session_key, author_id, author_name=None):
                return None

            def save(self, session):
                saved_sessions.append(session)

        provider._config = _configured_config()
        provider._manager = Manager()
        provider._session_key = "test-session"
        provider._session_initialized = True

        provider.sync_turn(msg, "assistant reply")

        assert provider._sync_thread is not None, (
            f"genuine message suppressed: {msg[:60]!r}"
        )
        provider._sync_thread.join(timeout=5)
        assert not provider._sync_thread.is_alive()
        assert manager_calls == ["test-session"], (
            f"genuine message suppressed: {msg[:60]!r}"
        )
        assert messages == [("user", msg), ("assistant", "assistant reply")]
        assert saved_sessions == [session]


def test_honcho_sync_turn_skips_empty_content():
    """Empty or whitespace-only turns must not be stored."""
    provider = HonchoMemoryProvider()
    manager_calls = []

    class Manager:
        def get_or_create(self, session_key):
            manager_calls.append(session_key)
            return SimpleNamespace()

    provider._config = _configured_config()
    provider._manager = Manager()
    provider._session_key = "test-session"
    provider._session_initialized = True

    provider.sync_turn("   ", "  ")

    assert provider._sync_thread is None
    assert manager_calls == []


def test_honcho_on_memory_write_mirrors_a_user_memory():
    """The memory-tool mirror writes the user's memory as a conclusion."""
    provider = HonchoMemoryProvider()
    cfg = _configured_config()
    conclusion_calls = []
    write_done = threading.Event()

    class Manager:
        def create_conclusion(self, session_key, content):
            conclusion_calls.append((session_key, content))
            write_done.set()

    provider._config = cfg
    provider._manager = Manager()
    provider._session_key = "test-session"
    provider._session_initialized = True

    provider.on_memory_write("add", "user", "prefers fail-open memory")

    assert write_done.wait(timeout=5), "memory mirror write never completed"
    assert conclusion_calls != []
