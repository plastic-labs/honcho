"""Walk a Slack workspace's channels and hand each record to a sink.

A channel is one container, its thread replies included: Slack lists a
channel's history without them, so each thread is read on its own and its
replies merged in by time. The ingest API keeps arrival order within a
session, so each channel's records are handed over oldest first.

Channels are selected the way a person would expect: by default the public
channels the app has been added to; a private channel only when it's named,
and only if the app is in it.
"""

import contextlib
import datetime
import json
import logging
import os
from collections import Counter
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, final

from honcho_connector_common.files import read_files

from honcho_slack.client import SlackClient, SlackError
from honcho_slack.mapping import (
    Container,
    Json,
    account,
    is_bot_message,
    mentioned,
    shared_files,
    to_record,
    ts_key,
)

logger = logging.getLogger(__name__)


class Sink(Protocol):
    """Where exported records go."""

    def container(self, container: Container) -> None:
        """A channel is about to be read. Its records follow."""
        ...

    def record(self, record: dict[str, Any]) -> None: ...

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        """The export finished: flush, and keep the accounts and summary."""
        ...


class SelectionError(ValueError):
    """The requested channels can't be read as asked."""


@dataclass
class Selection:
    """The channels to read, and the public ones left out because the app isn't in them."""

    channels: list[Container]
    not_joined: list[Container] = field(default_factory=list)
    # Names for channel mentions, by ID: every public channel's, and those of the
    # private ones selected.
    names: dict[str, str] = field(default_factory=dict)


def select(client: SlackClient, channel_ids: Collection[str] | None) -> Selection:
    """The channels to read: the public ones the app is in, or `channel_ids`.

    A private channel is read only when it's named. Slack lists a private
    channel only to an app that's in it, so naming one the app isn't in reads
    as unknown.

    Raises:
        SelectionError: `channel_ids` is empty, names a channel Slack doesn't
            list, or names one the app hasn't been added to.
    """
    if channel_ids is not None and not channel_ids:
        raise SelectionError("No channels selected")
    listed = {str(c["id"]): c for c in client.channels() if c.get("id")}
    public = [c for c in listed.values() if not c.get("is_private")]
    names = {c.id: c.name for c in _ordered(public)}
    if channel_ids is None:
        joined = [c for c in public if c.get("is_member")]
        return Selection(
            channels=_ordered(joined),
            not_joined=_ordered([c for c in public if not c.get("is_member")]),
            names=names,
        )
    unknown = sorted(set(channel_ids) - set(listed))
    if unknown:
        raise SelectionError(
            "No such channels, or private ones the app isn't in: " + ", ".join(unknown)
        )
    wanted = [listed[cid] for cid in channel_ids]
    outside = [c for c in wanted if not c.get("is_member")]
    if outside:
        names = ", ".join(f"#{c.name}" for c in _ordered(outside))
        raise SelectionError(
            f"The app isn't in {names}: add it to the channel (/invite) first"
        )
    channels = _ordered(wanted)
    return Selection(channels=channels, names=names | {c.id: c.name for c in channels})


def _ordered(channels: Iterable[Json]) -> list[Container]:
    found = [Container.from_channel(c) for c in channels]
    return sorted(found, key=lambda c: (c.name.casefold(), c.id))


@final
class Directory:
    """The workspace's accounts, integrations and channels, by ID, for naming them.

    Starts from `users.list`; an account it doesn't have (one from another
    workspace in a shared channel) is looked up once, when first seen. Channels
    are the public ones and those selected, so a private channel nobody selected
    isn't named.
    """

    def __init__(self, client: SlackClient) -> None:
        self._client = client
        self.users: dict[str, Json] = {}
        self.bots: dict[str, Json] = {}
        self.channels: dict[str, str] = {}
        self._missing: set[str] = set()

    def load(self) -> None:
        try:
            for user in self._client.users():
                self.users[str(user["id"])] = user
        except SlackError as error:
            logger.warning(
                "Couldn't list the workspace's people (%s); authors are named by ID",
                error,
            )

    def prepare(self, messages: Iterable[Json]) -> None:
        """Look up the accounts and integrations these messages name, if new."""
        for message in messages:
            wanted = [message.get("user"), message.get("parent_user_id")]
            wanted.extend(mentioned(message))
            for uid in wanted:
                if isinstance(uid, str) and uid and uid not in self.users:
                    self._look_up_user(uid)
            bot_id = message.get("bot_id")
            if isinstance(bot_id, str) and not message.get("user"):
                self._look_up_bot(bot_id)

    def _look_up_user(self, uid: str) -> None:
        if uid in self._missing:
            return
        try:
            user = self._client.user(uid)
        except SlackError as error:
            logger.warning("Couldn't look up account %s: %s", uid, error)
            user = None
        if user:
            self.users[uid] = user
        else:
            self._missing.add(uid)

    def _look_up_bot(self, bot_id: str) -> None:
        if bot_id in self.bots or bot_id in self._missing:
            return
        try:
            bot = self._client.bot(bot_id)
        except SlackError as error:
            logger.warning("Couldn't look up integration %s: %s", bot_id, error)
            bot = None
        if bot:
            self.bots[bot_id] = bot
        else:
            self._missing.add(bot_id)


def read_channel(
    client: SlackClient,
    channel_id: str,
    *,
    oldest: str | None = None,
    latest: str | None = None,
    threads_since: str | None = None,
) -> list[Json]:
    """A channel's messages and its threads' replies, oldest first.

    Only messages after `oldest` and up to `latest` are returned. Threads are
    found among the channel's messages after `threads_since` (`oldest` when not
    given), so a reply after `oldest` to a thread started before it is found
    only when its parent is that recent: Slack lists a channel's threads only
    through their parents. A reply also sent to the channel is listed once, as
    its thread has it.

    Raises:
        SlackError: the channel, or one of its threads, couldn't be read.
    """
    after = ts_key(oldest) if oldest is not None else None
    upto = ts_key(latest) if latest is not None else None
    since = threads_since if threads_since is not None else oldest
    found: dict[str, Json] = {}

    def keep(message: Json, *, replace: bool = False) -> None:
        key = ts_key(message["ts"])
        if (after is None or key > after) and (upto is None or key <= upto):
            if replace:
                found[str(message["ts"])] = message
            else:
                found.setdefault(str(message["ts"]), message)

    upper = None if latest is None else str(ts_key(latest) + 1)
    for message in client.history(channel_id, oldest=since, latest=upper):
        keep(message)
        ts = str(message["ts"])
        if not message.get("reply_count") or str(message.get("thread_ts", ts)) != ts:
            continue
        newest_reply = message.get("latest_reply")
        if after is not None and newest_reply and ts_key(newest_reply) <= after:
            continue
        try:
            for reply in client.replies(channel_id, ts, oldest=oldest):
                if str(reply["ts"]) != ts:
                    # A reply also sent to the channel is in its history too, but
                    # that copy can leave out attachments: the thread's is whole.
                    keep(reply, replace=True)
        except SlackError as error:
            if error.code != "thread_not_found":  # deleted while being read
                raise
    return sorted(found.values(), key=lambda m: ts_key(m["ts"]))


@dataclass
class Stats:
    records: int = 0
    """Messages and the text files attached to them."""
    skipped: Counter[str] = field(default_factory=Counter)
    containers: int = 0
    unreadable: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.unreadable


def export(
    client: SlackClient,
    make_sink: Callable[[], Sink],
    *,
    channel_ids: Collection[str] | None = None,
    limit_per_container: int | None = None,
    progress: Callable[[str], None] = logger.info,
) -> tuple[Stats, Sink]:
    """Read the selected channels into a sink, each channel oldest first.

    The sink is made only once the selection is known to be valid, so a bad
    selection never creates a workspace or an output file.

    Raises:
        SelectionError: see `select`.
        SlackError: the token was refused, or the channels couldn't be listed.
    """
    team = client.team()
    team_id = str(team["team_id"])
    selection = select(client, channel_ids)
    if selection.not_joined:
        progress(
            f"{len(selection.not_joined)} public channels left out: the app isn't in"
            + " them (/invite it, or name channels with --channel)"
        )
    sink = make_sink()
    stats = Stats()
    directory = Directory(client)
    directory.load()
    directory.channels.update(selection.names)

    accounts: dict[str, dict[str, Any]] = {}
    for container in selection.channels:
        sink.container(container)
        stats.containers += 1
        count = 0
        try:
            messages = read_channel(client, container.id)
        except SlackError as error:
            logger.warning("Couldn't read #%s: %s", container.name, error)
            stats.unreadable.append(container.id)
            progress(f"#{container.name}: unreadable")
            continue
        directory.prepare(messages)
        before = stats.records
        for message in messages:
            record = to_record(
                message,
                container,
                team_id,
                directory.users,
                directory.bots,
                channels=directory.channels,
                workspace_url=team.get("url"),
            )
            if record is None:
                stats.skipped["notice_or_empty"] += 1
                continue
            _keep_accounts(
                accounts,
                record,
                directory,
                is_bot_message(message) and not message.get("user"),
            )
            sink.record(record)
            stats.records += 1
            files = read_files(record, shared_files(message, container.id), client.file)
            for file_record in (r for found in files.values() for r in found):
                sink.record(file_record)
                stats.records += 1
            count += 1
            if limit_per_container is not None and count >= limit_per_container:
                break
        progress(f"#{container.name}: {stats.records - before} records")

    summary = {
        "source": "slack",
        "source_instance": team_id,
        "exported_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "records": stats.records,
        "containers": stats.containers,
        "skipped": dict(stats.skipped),
        "unreadable_containers": stats.unreadable,
        "public_channels_not_joined": [c.id for c in selection.not_joined],
        "complete": stats.complete,
    }
    sink.close(accounts.values(), summary)
    return stats, sink


def _keep_accounts(
    accounts: dict[str, dict[str, Any]],
    record: dict[str, Any],
    directory: Directory,
    bot: bool,
) -> None:
    people = [(record["author"], bot), *((p, False) for p in record["participants"])]
    for found, is_bot in people:
        uid = found["id"]
        if uid in accounts:
            continue
        user = directory.users.get(uid)
        accounts[uid] = (
            account(user, bot=is_bot)
            if user is not None
            else {
                "id": uid,
                "display_name": found["name"],
                "bot": bool(found.get("bot")),
            }
        )


def inside_git_worktree(path: Path) -> bool:
    """Whether `path` is inside a git checkout, where exported data could get committed."""
    for parent in [path.resolve(), *path.resolve().parents]:
        if (parent / ".git").exists():
            return True
    return False


@final
class JsonlSink:
    """Writes `records.jsonl`, `accounts.jsonl`, `containers.jsonl` and `export.json`.

    Refuses a directory inside a git checkout unless `allow_git_dir`, so exported
    messages don't end up committed. The directory is opened once, refusing a
    symlink, and every file is created inside that open directory without
    following symlinks, owner-only, so nothing redirects the writes afterwards.
    """

    def __init__(self, directory: Path, *, allow_git_dir: bool = False):
        if inside_git_worktree(directory) and not allow_git_dir:
            raise SelectionError(
                f"{directory} is inside a git checkout, where exported messages"
                + " could be committed. Choose another directory."
            )
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory: Path = directory
        self._dir: int = os.open(
            directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        self._records: Any = self._create("records.jsonl")
        self._containers: Any = self._create("containers.jsonl")

    def _create(self, name: str) -> Any:
        # A file left by an earlier export is unlinked, not truncated: it could
        # be a hard link to a file elsewhere, which truncating would overwrite.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name, dir_fd=self._dir)
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=self._dir,
        )
        return os.fdopen(fd, "w", encoding="utf-8")

    def container(self, container: Container) -> None:
        self._containers.write(
            json.dumps({**container.as_record(), "private": container.private}) + "\n"
        )

    def record(self, record: dict[str, Any]) -> None:
        self._records.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        self._records.close()
        self._containers.close()
        with self._create("accounts.jsonl") as f:
            for item in sorted(accounts, key=lambda a: a["id"]):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with self._create("export.json") as f:
            f.write(json.dumps(summary, indent=2) + "\n")
        os.close(self._dir)
