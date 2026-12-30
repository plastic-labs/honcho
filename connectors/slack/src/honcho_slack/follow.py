"""`honcho ingest from slack --follow`: catch up, then follow a workspace live.

The follower keeps a cursor per channel: the newest message `ts` such that every
message up to it was accepted by ingest or deliberately skipped (a notice, or a
bot record nobody answered). A thread's replies are in their channel, so the
channel's cursor covers them too. The cursors are the position it saves in
Honcho, so a restart, on any machine, carries on from them.

* **Catch-up** reads each channel's history after its cursor over the Web API,
  with the replies of threads started in the last `REPLY_LOOKBACK` before it.
  It runs at the start and whenever a new Socket Mode connection opens (events
  between two connections can be missed), and after events were dropped
  because the follower fell behind. It also reads the bot window before the
  cursor again, as context for the bot filter only.
* **Live events** come over Socket Mode: a websocket the follower opens itself
  with the app-level token, so nothing has to reach the machine it runs on.
  Slack's event payloads carry the same message JSON the Web API returns, so a
  live message becomes a record exactly as an exported one does.
* **What it promises:** after any downtime, new messages are recovered from
  history, and so are new replies in threads started within `REPLY_LOOKBACK`
  of the cursor; a reply in an older thread posted while the follower was down
  isn't seen, nor a message created and deleted while it was down. Edits and
  deletes are best effort: taken while connected, and they change stored
  records only during the dry run.
* **Attached text files** are records of their own, sent with their message, and
  a message counts as sent only once they are too. A delete names only the
  message, so the files' records go with it only when this run sent them.

Experimental, like the rest of ingest.
"""

from __future__ import annotations

import datetime
import json
import logging
import queue
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Protocol

import httpx
from honcho_connector_common.files import SentFiles, read_files

from honcho_slack.client import API_BASE, TOKEN_ERRORS, SlackClient, SlackError
from honcho_slack.export import (
    Directory,
    SelectionError,
    read_channel,
    select,
)
from honcho_slack.mapping import (
    Container,
    Json,
    clean_name,
    delete_record,
    obj,
    shared_files,
    source_id,
    to_record,
    ts_key,
    ts_time,
)

logger = logging.getLogger(__name__)

# Live events waiting for the follower; past this they're dropped and caught up.
QUEUE_SIZE = 10_000
FLUSH_RECORDS = 100
FLUSH_SECONDS = 5.0
MAX_BACKOFF = 60.0
# While Honcho is failing, stop reading once this many records wait to be sent.
MAX_PENDING = 1_000
# How long before reading a channel again after Slack failed to answer.
RETRY_SECONDS = 60.0
# A catch-up finds new replies in threads started this long before the cursor:
# Slack lists a channel's threads only through their parents.
REPLY_LOOKBACK = datetime.timedelta(days=7)

# The smallest step between two `ts`: a cursor this far before a message
# leaves that message after it.
_TICK = Decimal("0.000001")

# The events the follower reads. The app subscribes to them (bot events) in
# its Event Subscriptions; the rest are acknowledged and let go.
EVENTS = frozenset(
    {
        "message",
        "member_joined_channel",
        "channel_left",
        "channel_rename",
        # The same two changes, as Slack reports them for private channels.
        "group_left",
        "group_rename",
    }
)


def _deletes(event: Json) -> bool:
    """Whether a message event is a delete: a removed message, or a thread
    parent's tombstone (reported as a change)."""
    subtype = event.get("subtype")
    if subtype == "message_deleted":
        return True
    return subtype == "message_changed" and (
        obj(event.get("message")).get("subtype") == "tombstone"
    )


def backoff(failures: int) -> float:
    """Seconds to wait before reconnecting after `failures` failures in a row."""
    return min(MAX_BACKOFF, 2.0 ** min(failures, 16))


class Flushed(Protocol):
    settled: set[str]
    held: set[str]
    error: str | None


class FollowSink(Protocol):
    """What `honcho ingest from slack --follow` hands over: `honcho_cli.follow`."""

    stop: threading.Event
    window: datetime.timedelta

    def container(self, name: str) -> None: ...

    def record(self, record: Mapping[str, Any]) -> None: ...

    def context(self, record: Mapping[str, Any]) -> None: ...

    def flush(self, *, live: bool = True) -> Flushed: ...

    def position(self, instance: str) -> dict[str, Any] | None: ...

    def save_position(
        self,
        instance: str,
        position: dict[str, Any],
        *,
        last_record_at: datetime.datetime | None = None,
        error: str | None = None,
    ) -> bool: ...


FOLLOW_METHODS = ("context", "flush", "position", "save_position")


class Events(Protocol):
    """Live events, in the order Slack sent them.

    Each is `{"type": "hello"}` when a connection opens, or
    `{"type": "event", "event": <Slack event>}`.
    """

    def start(self) -> None: ...

    def get(self, timeout: float) -> Json | None:
        """The next event, or None after `timeout` seconds."""
        ...

    def take_overflow(self) -> bool:
        """Whether events were dropped since the last call."""
        ...

    def drain(self) -> Sequence[Json]:
        """Every event waiting, taken off the queue."""
        ...

    def failure(self) -> str | None:
        """Why the connection stopped for good, once it has."""
        ...

    def close(self) -> None: ...


class _Refused(Exception):
    """Slack refused the app-level token: trying again won't help."""


class SocketModeEvents:
    """Slack's live events over Socket Mode, read in a thread of their own.

    The thread opens a connection with the app-level token, acknowledges every
    envelope at once, and queues the events the follower reads; it never blocks
    on the follower. When the queue is full an event is dropped and the overflow
    flag set, so the follower catches up from history instead. Slack closes a
    connection now and then (it says so first); the thread opens a new one, and
    the `hello` that starts it tells the follower to catch up.
    """

    def __init__(
        self,
        app_token: str,
        *,
        size: int = QUEUE_SIZE,
        base_url: str = API_BASE,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._token: str = app_token
        self._base_url: str = base_url
        self._transport: httpx.BaseTransport | None = transport
        self._queue: queue.Queue[Json] = queue.Queue(size)
        self._overflow: threading.Event = threading.Event()
        self._closing: threading.Event = threading.Event()
        self._failure: str | None = None
        self._socket: Any = None
        self._thread: threading.Thread = threading.Thread(
            target=self._run, name="slack-socket-mode", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def get(self, timeout: float) -> Json | None:
        try:
            return self._queue.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return None

    def take_overflow(self) -> bool:
        if not self._overflow.is_set():
            return False
        self._overflow.clear()
        return True

    def drain(self) -> list[Json]:
        drained: list[Json] = []
        while True:
            try:
                drained.append(self._queue.get_nowait())
            except queue.Empty:
                return drained

    def failure(self) -> str | None:
        return self._failure

    def close(self) -> None:
        """Disconnect, waiting a few seconds at most (the thread is a daemon)."""
        self._closing.set()
        socket = self._socket
        if socket is not None:
            try:
                socket.close()
            except Exception:  # best effort: the process is stopping anyway
                logger.debug("The Socket Mode connection didn't close cleanly")
        self._thread.join(3)

    def receive(self, frame: str | bytes) -> tuple[str | None, bool]:
        """One frame from Slack: queue what the follower reads.

        Returns the acknowledgement to send back (None when the frame needs
        none) and whether Slack asked for a new connection.
        """
        try:
            envelope = obj(json.loads(frame))
        except ValueError:
            return None, False
        kind = envelope.get("type")
        if kind == "hello":
            self._put({"type": "hello"})
            return None, False
        if kind == "disconnect":
            return None, True
        envelope_id = envelope.get("envelope_id")
        ack = json.dumps({"envelope_id": envelope_id}) if envelope_id else None
        if kind == "events_api":
            event = obj(obj(envelope.get("payload")).get("event"))
            if event.get("type") in EVENTS:
                self._put({"type": "event", "event": event})
        return ack, False

    def _put(self, item: Json) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self._overflow.set()

    def _open_url(self) -> str:
        """A websocket URL for a new connection (`apps.connections.open`).

        Raises:
            _Refused: Slack refused the token.
            SlackError: it failed in a way that may pass.
        """
        with httpx.Client(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {self._token}"},
            transport=self._transport,
            timeout=30,
        ) as http:
            try:
                response = http.post("/apps.connections.open")
            except httpx.TransportError as error:
                raise SlackError(
                    "apps.connections.open", type(error).__name__, retryable=True
                ) from None
        if response.status_code >= 400:
            raise SlackError(
                "apps.connections.open", str(response.status_code), retryable=True
            )
        try:
            body = obj(response.json())
        except ValueError:
            raise SlackError(
                "apps.connections.open", "not JSON", retryable=True
            ) from None
        if body.get("ok") and isinstance(body.get("url"), str):
            return str(body["url"])
        code = str(body.get("error") or "error")[:100]
        if code in TOKEN_ERRORS or code in ("missing_scope", "not_allowed_token_type"):
            raise _Refused(code)
        raise SlackError("apps.connections.open", code, retryable=True)

    def _run(self) -> None:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect

        failures = 0
        while not self._closing.is_set():
            try:
                url = self._open_url()
                with connect(url, open_timeout=30, close_timeout=3) as socket:
                    self._socket = socket
                    failures = 0
                    asked = False
                    for frame in socket:
                        ack, asked = self.receive(frame)
                        if ack is not None:
                            socket.send(ack)
                        if asked or self._closing.is_set():
                            break
                if not asked:
                    # Closed without Slack saying it would: don't spin on it.
                    self._closing.wait(1.0)
            except _Refused as error:
                self._fail(
                    f"Slack refused the app-level token ({error}): it should be an"
                    + " xapp- token with connections:write, and Socket Mode on"
                )
                return
            except (SlackError, OSError, WebSocketException) as error:
                if self._closing.is_set():
                    return
                failures += 1
                delay = backoff(failures)
                reason = (
                    error if isinstance(error, SlackError) else type(error).__name__
                )
                logger.warning(
                    "The Slack connection failed (%s); reconnecting in %.0fs",
                    reason,
                    delay,
                )
                self._closing.wait(delay)
            except Exception as error:
                self._fail(f"the Slack connection failed ({type(error).__name__})")
                return
            finally:
                self._socket = None

    def _fail(self, reason: str) -> None:
        if not self._closing.is_set() and self._failure is None:
            self._failure = reason


@dataclass
class _Cursor:
    at: Decimal = Decimal(0)
    """Every message up to this `ts` is settled; 0 before the first."""
    pending: dict[Decimal, set[str]] = field(default_factory=dict)
    """Messages handed to the sink since, and which of each one's records (its
    own, and its files') aren't settled yet."""
    done: Decimal = Decimal(0)
    """The newest message taken off `pending` (settled, with all before it)."""


@dataclass
class FollowStats:
    records: int = 0
    files: int = 0
    edits: int = 0
    deletes: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    catch_ups: int = 0


class Follower:
    """Catch up a workspace's selected channels, then follow them live."""

    def __init__(
        self,
        client: SlackClient,
        sink: FollowSink,
        events: Events,
        *,
        channel_ids: Collection[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.client: SlackClient = client
        self.sink: FollowSink = sink
        self.events: Events = events
        self.channel_ids: Collection[str] | None = channel_ids
        self.clock: Callable[[], float] = clock
        self.wall: Callable[[], float] = wall
        self.stats: FollowStats = FollowStats()
        self.team: str = ""
        self.containers: dict[str, Container] = {}
        self.cursors: dict[str, _Cursor] = {}
        self.directory: Directory = Directory(client)
        self._bot_user: str = ""
        self._workspace_url: str | None = None
        self._sent_files: SentFiles = SentFiles()
        self._where: dict[str, tuple[str, Decimal]] = {}
        # Channels whose cursor mustn't move until a catch-up has read them
        # again, with the overflow epoch that put them there.
        self._gaps: dict[str, int] = {}
        self._epoch: int = 0
        self._catch_up_wanted: bool = False
        self._catching_up: bool = False
        self._new: list[str] = []
        self._later: dict[str, float] = {}
        self._problems: dict[str, str] = {}
        self._stopping: str | None = None
        # Live messages for channels whose history is still unread, handed over
        # once it's read: the bot filter needs a channel's records in order.
        self._held_live: dict[str, list[Json]] = {}
        self._handed: int = 0
        self._failures: int = 0
        self._next_flush: float = clock() + FLUSH_SECONDS
        self._saved: tuple[dict[str, Any], str | None] | None = None

    # Running ---------------------------------------------------------------------

    def run(self) -> FollowStats:
        """Follow until the sink's `stop` is set; then send, save and return.

        Raises SystemExit with the reason when the connection stops for good (a
        refused token) or the workspace or selection can't be read at the start.
        """
        try:
            who = self.client.team()
        except SlackError as error:
            if error.code in TOKEN_ERRORS:
                raise SystemExit(f"Slack refused the token ({error.code})") from None
            raise SystemExit(f"Couldn't read the workspace: {error}") from None
        self.team = str(who["team_id"])
        self._bot_user = str(who.get("user_id") or "")
        self._workspace_url = who.get("url")
        position = self.sink.position(self.team) or {}
        for cid, ts in obj(position.get("channels")).items():
            try:
                self.cursors[str(cid)] = _Cursor(at=ts_key(ts))
            except ValueError:
                logger.warning("Ignoring a malformed saved position for %s", cid)
        self._select()
        self.directory.load()
        logger.info("Connecting to Slack…")
        self.events.start()
        try:
            failure = self._follow()
        except KeyboardInterrupt:
            raise  # a second Ctrl-C: stop at once (the connection's thread is a daemon)
        except BaseException:
            self.events.close()
            raise
        self.events.close()
        self._flush()
        self._save(failure)
        if failure is not None:
            raise SystemExit(f"Stopped following: {failure}")
        return self.stats

    def _follow(self) -> str | None:
        while not self.sink.stop.is_set():
            failure = self.events.failure() or self._stopping
            if failure is not None:
                return failure
            self._check_overflow()
            if self._catch_up_wanted:
                self._catch_up_all()
                continue
            now = self.clock()
            for cid, when in list(self._later.items()):
                if when <= now:
                    del self._later[cid]
                    self._new.append(cid)
            if self._new:
                container = self.containers.get(self._new.pop(0))
                if container is not None:
                    self._catch_up(container)
                continue
            if not self._waiting_for_honcho():
                event = self.events.get(
                    min(1.0, max(0.05, self._next_flush - self.clock()))
                )
                if event is not None:
                    self._handle(event)
            self._keep_up()
        return None

    # Catching up -------------------------------------------------------------------

    def _catch_up_all(self) -> None:
        """Read every selected channel from its cursor."""
        self._catch_up_wanted = False
        self._catching_up = True
        try:
            self._check_overflow()
            if self.stats.catch_ups:
                self._relist()
            else:
                self._read_clock()
            self._new.clear()
            for cid in list(self.containers):
                if self.sink.stop.is_set():
                    return
                container = self.containers.get(cid)
                if container is not None:
                    self._catch_up(container)
            self.stats.catch_ups += 1
            if self._flush():
                self._save()
            logger.info(
                "Caught up on %d channels; following live", len(self.containers)
            )
        finally:
            self._catching_up = False

    def _select(self) -> None:
        """List the selected channels and follow them; the first catch-up reads them.

        Raises SystemExit when they can't be listed.
        """
        try:
            selection = select(self.client, self.channel_ids)
        except SelectionError as error:
            raise SystemExit(str(error)) from None
        except SlackError as error:
            raise SystemExit(
                f"Couldn't list the workspace's channels: {error}"
            ) from None
        if selection.not_joined:
            logger.info(
                "%d public channels left out: the app isn't in them (/invite it)",
                len(selection.not_joined),
            )
        self.directory.channels.update(selection.names)
        for container in selection.channels:
            self._add(container, catch_up=False)

    def _now(self) -> float:
        """Now, by this machine's clock or Slack's, whichever is later.

        A catch-up reads up to now: a message posted before the connection
        opened must be read, even when this machine's clock lags Slack's.
        Slack's clock comes in whole seconds, so a second is added.
        """
        slack = self.client.server_time
        return max(self.wall(), slack + 1 if slack is not None else 0.0)

    def _read_clock(self) -> None:
        """Hear Slack's clock now: the connection just opened."""
        try:
            self.client.team()
        except SlackError as error:
            logger.debug("Couldn't read Slack's clock: %s", error)

    def _relist(self) -> None:
        """List the selected channels again before a later catch-up.

        A channel the app joined or left while the connection was down, or
        while events were dropped, sent its event to no one: the listing is
        what's true now. When it can't be listed, the channels known are read.
        """
        try:
            selection = select(self.client, self.channel_ids)
        except (SelectionError, SlackError) as error:
            logger.warning("Couldn't list the channels again (%s)", error)
            return
        wanted = {c.id for c in selection.channels}
        for cid in list(self.containers):
            if cid not in wanted:
                logger.info(
                    "The app isn't in #%s any more; not following it",
                    self.containers[cid].name,
                )
                self._unfollow(cid)
        self.directory.channels.update(selection.names)
        for container in selection.channels:
            self._add(container, catch_up=False)

    def _catch_up(self, container: Container) -> None:
        """Read one channel's history after its cursor."""
        cid = container.id
        self._check_overflow()
        epoch = self._epoch
        before = self._cursor(cid).at
        # Every read stops at when this one began: a thread read after the
        # history could otherwise bring a reply newer than a message the
        # history missed, and move the cursor past it. Newer ones come live.
        latest = f"{Decimal(str(self._now())):.6f}"
        try:
            if before:
                window = Decimal(int(self.sink.window.total_seconds()))
                lookback = Decimal(int(REPLY_LOOKBACK.total_seconds()))
                oldest = str(before - window)
                messages = read_channel(
                    self.client,
                    cid,
                    oldest=oldest,
                    latest=latest,
                    threads_since=str(before - max(window, lookback)),
                )
            else:
                messages = read_channel(self.client, cid, latest=latest)
            self.directory.prepare(messages)
            self.sink.container(f"#{container.name}")
            for message in messages:
                key = ts_key(message["ts"])
                record = self._record(message, container)
                if key <= before:
                    if record is not None:
                        self.sink.context(record)
                    continue
                self._take(cid, key, record, message)
                self._keep_up()
                if self.sink.stop.is_set():
                    return
        except SlackError as error:
            if error.code in TOKEN_ERRORS:
                self._stopping = f"Slack refused the token ({error.code})"
                return
            if not error.retryable:
                logger.warning(
                    "Can't read #%s (%s); not following it", container.name, error
                )
                self._unfollow(cid)
                return
            logger.warning(
                "Couldn't read #%s (%s); trying again soon", container.name, error
            )
            self._problems[cid] = f"#{container.name}: {error}"
            self._later[cid] = self.clock() + RETRY_SECONDS
            # Live messages mustn't move the cursor past the unread history.
            self._gaps[cid] = self._epoch
            return
        self._problems.pop(cid, None)
        self._check_overflow()
        if self._gaps.get(cid, -1) <= epoch:
            self._gaps.pop(cid, None)
            self._release_live(container)
        self._advance(cid)

    def _check_overflow(self) -> None:
        if not self.events.take_overflow():
            return
        logger.warning("Fell behind Slack's live events; catching up from history")
        self._epoch += 1
        for cid in self.containers:
            self._gaps[cid] = self._epoch
        self._catch_up_wanted = True
        # Empty the queue, so what arrives during the catch-up has room. New
        # messages in it come back with the history; deletes and channel
        # changes are taken now; edits are let go: best effort.
        for item in self.events.drain():
            if self.sink.stop.is_set():
                break
            event = obj(item.get("event"))
            if item.get("type") != "event":
                continue
            if event.get("type") != "message" or _deletes(event):
                self._handle(item)

    # Live events -------------------------------------------------------------------

    def _handle(self, item: Json) -> None:
        if item.get("type") == "hello":
            logger.info("Connected to Slack; catching up on what was missed")
            self._catch_up_wanted = True
            return
        event = obj(item.get("event"))
        kind = event.get("type")
        if kind == "message":
            self._message(event)
        elif kind == "member_joined_channel":
            self._joined(event)
        elif kind in ("channel_left", "group_left"):
            cid = str(event.get("channel"))
            if cid in self.containers:
                logger.info(
                    "The app left #%s; not following it", self.containers[cid].name
                )
                self._unfollow(cid)
        elif kind in ("channel_rename", "group_rename"):
            channel = obj(event.get("channel"))
            cid = str(channel.get("id"))
            name = clean_name(channel.get("name"))
            if cid in self.directory.channels and name:
                self.directory.channels[cid] = name
            if cid in self.containers and name:
                self.containers[cid] = replace(self.containers[cid], name=name)

    def _message(self, event: Json) -> None:
        container = self.containers.get(str(event.get("channel")))
        if container is None:
            return
        subtype = event.get("subtype")
        if subtype == "message_changed":
            self._edited(container, event)
        elif subtype == "message_deleted":
            self._deleted(container, event.get("deleted_ts"))
        elif "ts" in event:
            if container.id in self._gaps:
                self._hold_live(container.id, event)
                return
            self.directory.prepare([event])
            record = self._record(event, container)
            self._take(container.id, ts_key(event["ts"]), record, event)

    def _hold_live(self, cid: str, event: Json) -> None:
        """Keep a live message until its channel's history is read."""
        held = self._held_live.setdefault(cid, [])
        if len(held) < MAX_PENDING:
            held.append(event)
            return
        # Too many: the next catch-up reads them all from history instead.
        del self._held_live[cid]
        if cid not in self._new and cid not in self._later:
            self._new.append(cid)

    def _release_live(self, container: Container) -> None:
        """Hand over the live messages kept while the channel's history was unread."""
        held = self._held_live.pop(container.id, [])
        if not held:
            return
        self.directory.prepare(held)
        for event in held:
            key = ts_key(event["ts"])
            self._take(container.id, key, self._record(event, container), event)

    def _edited(self, container: Container, event: Json) -> None:
        message = obj(event.get("message"))
        if message.get("subtype") == "tombstone":
            # A thread's parent was deleted; its replies stay.
            self._deleted(container, message.get("ts"))
            return
        if "ts" not in message:
            return
        self.directory.prepare([message])
        record = self._record(message, container)
        if record is None:
            return
        if record["revised_at"] is None:
            # No edit time: Slack adds a link preview or counts a thread's
            # replies this way, but an app rewriting its own message may too.
            # Only a change in what the message says is an edit.
            previous = obj(event.get("previous_message"))
            if previous:
                before = self._record(previous, container)
                if before is not None and before["content"] == record["content"]:
                    return
            when = event.get("event_ts") or event.get("ts") or message.get("ts")
            record["revised_at"] = ts_time(when).isoformat()
        self.sink.container(f"#{container.name}")
        self.sink.record(record)
        self._handed += 1
        self.stats.edits += 1
        kept = {file.source_id for file in shared_files(message, container.id)}
        for record_id in self._sent_files.drop(record["source_id"], keep=kept):
            self._delete(record_id)
        self._take_files(record, container.id, message)

    def _deleted(self, container: Container, ts: Any) -> None:
        if ts is None:
            return
        message_id = source_id(container.id, ts)
        for record_id in (message_id, *self._sent_files.drop(message_id)):
            self._delete(record_id)
        self.stats.deletes += 1

    def _delete(self, record_id: str) -> None:
        self.sink.record(delete_record(self.team, record_id))
        self._handed += 1

    def _joined(self, event: Json) -> None:
        """The app was added to a channel: follow it, if it's one it should."""
        cid = str(event.get("channel"))
        if event.get("user") != self._bot_user or cid in self.containers:
            return
        if self.channel_ids is not None and cid not in self.channel_ids:
            return
        try:
            channel = self.client.channel(cid)
        except SlackError as error:
            logger.warning("Couldn't look up channel %s: %s", cid, error)
            return
        if channel is None:
            return
        container = Container.from_channel(channel)
        if container.private and self.channel_ids is None:
            return  # a private channel is followed only when named
        logger.info("The app joined #%s; following it", container.name)
        self._add(container)

    def _add(self, container: Container, *, catch_up: bool = True) -> None:
        """Follow a channel; one not followed before is queued for a catch-up."""
        known = container.id in self.containers
        self.containers[container.id] = container
        self.directory.channels[container.id] = container.name
        if known:
            return
        if catch_up:
            self._new.append(container.id)
        # Until its first catch-up its cursor can't move: a live message in it
        # would otherwise skip the history before it.
        self._gaps.setdefault(container.id, self._epoch)

    def _unfollow(self, cid: str) -> None:
        self.containers.pop(cid, None)
        self._held_live.pop(cid, None)
        self._problems.pop(cid, None)
        self._later.pop(cid, None)
        if cid in self._new:
            self._new.remove(cid)

    # Records and cursors -------------------------------------------------------------

    def _record(self, message: Json, container: Container) -> dict[str, Any] | None:
        try:
            return to_record(
                message,
                container,
                self.team,
                self.directory.users,
                self.directory.bots,
                channels=self.directory.channels,
                workspace_url=self._workspace_url,
            )
        except (KeyError, TypeError, ValueError) as error:
            logger.warning(
                "Skipping a malformed message in #%s: %r", container.name, error
            )
            return None

    def _take(
        self, cid: str, key: Decimal, record: dict[str, Any] | None, message: Json
    ) -> None:
        """Hand a new message's records to the sink, and track them for the cursor."""
        if record is None:
            self.stats.skipped["notice_or_empty"] += 1
            self._track(cid, key, [])
            return
        self.sink.container(f"#{self.containers[cid].name}")
        self.sink.record(record)
        self._handed += 1
        self.stats.records += 1
        files = self._take_files(record, cid, message)
        self._track(cid, key, [str(record["source_id"]), *files])

    def _take_files(self, record: dict[str, Any], cid: str, message: Json) -> list[str]:
        """Hand over the records of a message's text files that weren't yet;
        their source IDs."""
        message_id = str(record["source_id"])
        new = self._sent_files.unsent(message_id, shared_files(message, cid))
        files = read_files(record, new, self.client.file)
        self._sent_files.add(message_id, files)
        records = [r for found in files.values() for r in found]
        for file_record in records:
            self.sink.record(file_record)
        self._handed += len(records)
        self.stats.files += len(files)
        return [str(r["source_id"]) for r in records]

    def _cursor(self, cid: str) -> _Cursor:
        return self.cursors.setdefault(cid, _Cursor())

    def _track(self, cid: str, key: Decimal, source_ids: Collection[str]) -> None:
        """Wait for a message's records to settle; one without any already is."""
        cursor = self._cursor(cid)
        if key <= cursor.at:
            return  # sent again: ingest takes it as a duplicate
        waiting = cursor.pending.get(key)
        if waiting is not None and not waiting:
            return  # settled already
        cursor.pending[key] = {*(waiting or ()), *source_ids}
        for record_id in source_ids:
            self._where[record_id] = (cid, key)

    def _advance(self, cid: str) -> None:
        cursor = self._cursor(cid)
        for key in sorted(cursor.pending):
            if cursor.pending[key]:
                break
            del cursor.pending[key]
            cursor.done = max(cursor.done, key)
        if cid in self._gaps:
            return
        # What was settled during a gap can be newer than history a catch-up
        # has handed out since: stop just before the oldest message unsettled.
        limit = cursor.done
        if cursor.pending:
            limit = min(limit, min(cursor.pending) - _TICK)
        cursor.at = max(cursor.at, limit)

    # Sending and saving ----------------------------------------------------------------

    def _waiting_for_honcho(self) -> bool:
        return bool(self._failures) and self._handed >= MAX_PENDING

    def _keep_up(self) -> None:
        """Flush when due; while Honcho is failing and a lot waits, stop reading."""
        while not self.sink.stop.is_set():
            if self._flush_due() and self._flush():
                self._save()
            if not self._waiting_for_honcho():
                return
            self.sink.stop.wait(max(0.05, self._next_flush - self.clock()))

    def _flush_due(self) -> bool:
        if self.clock() >= self._next_flush:
            return True
        return not self._failures and self._handed >= FLUSH_RECORDS

    def _flush(self) -> bool:
        """Send what's pending and move the cursors; False when Honcho failed."""
        flushed = self.sink.flush(live=not self._catching_up)
        touched: set[str] = set()
        for record_id in flushed.settled - flushed.held:
            where = self._where.pop(record_id, None)
            if where is None:
                continue
            cid, key = where
            cursor = self.cursors.get(cid)
            if cursor is not None and (waiting := cursor.pending.get(key)):
                waiting.discard(record_id)
                touched.add(cid)
        for cid in touched:
            self._advance(cid)
        now = self.clock()
        if flushed.error is None:
            if self._failures:
                logger.info("Honcho is answering again")
            self._failures = 0
            self._handed = 0
            self._next_flush = now + FLUSH_SECONDS
            return True
        self._failures += 1
        delay = min(MAX_BACKOFF, FLUSH_SECONDS * 2 ** min(self._failures, 8))
        logger.warning(
            "Couldn't send to Honcho (%s); trying again in %.0fs", flushed.error, delay
        )
        self._next_flush = now + delay
        return False

    def _save(self, failure: str | None = None) -> None:
        position: dict[str, Any] = {
            "channels": {
                cid: _ts(cursor.at)
                for cid, cursor in sorted(self.cursors.items())
                if cursor.at
            }
        }
        error = failure or ("; ".join(self._problems.values())[:2000] or None)
        if self._saved == (position, error):
            return
        newest = max((cursor.at for cursor in self.cursors.values()), default=0)
        saved = self.sink.save_position(
            self.team,
            position,
            last_record_at=ts_time(newest) if newest else None,
            error=error,
        )
        if saved:
            self._saved = (position, error)


def _ts(key: Decimal) -> str:
    """A cursor as Slack writes a `ts`: seconds, a dot, six digits."""
    return f"{key:.6f}"


__all__ = [
    "EVENTS",
    "FOLLOW_METHODS",
    "REPLY_LOOKBACK",
    "Events",
    "Follower",
    "FollowSink",
    "FollowStats",
    "SocketModeEvents",
]
