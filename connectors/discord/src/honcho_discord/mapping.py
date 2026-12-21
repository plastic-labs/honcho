"""Discord REST objects to Honcho ingest records.

Pure functions over the JSON Discord's REST API returns, so they can be tested
without a server. A record keeps what the source sent: the message text, with
mentions written as the names the server shows, its timestamps, the channel or
thread it was posted in, its author and the people it names, and a link back to
it. A text file attached to it is a record of its own (`shared_files`).
"""

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from honcho_connector_common.files import SharedFile
from honcho_connector_common.mentions import write_names

SOURCE = "discord"

# Channel types (https://discord.com/developers/docs/resources/channel).
TEXT = 0
VOICE = 2
CATEGORY = 4
ANNOUNCEMENT = 5
ANNOUNCEMENT_THREAD = 10
PUBLIC_THREAD = 11
PRIVATE_THREAD = 12
FORUM = 15
STAGE = 13
MEDIA = 16
THREAD_TYPES = frozenset({ANNOUNCEMENT_THREAD, PUBLIC_THREAD, PRIVATE_THREAD})
# Channels whose own history holds messages (voice and stage channels have a
# text chat). Forum and media channels hold messages only in their threads.
MESSAGE_CHANNEL_TYPES = frozenset({TEXT, ANNOUNCEMENT, VOICE, STAGE})
THREAD_PARENT_TYPES = frozenset({TEXT, ANNOUNCEMENT, FORUM, MEDIA})
EXPORTABLE_TYPES = MESSAGE_CHANNEL_TYPES | THREAD_PARENT_TYPES

# The ingest API's limits, so one message can't get a whole batch refused.
MAX_NAME = 512
MAX_CONTENT = 25_000
MAX_PARTICIPANTS = 100

# Message types that carry what someone wrote. The rest (joins, pins, thread
# created, boosts) are system notices and aren't records.
# https://discord.com/developers/docs/resources/message#message-object-message-types
MESSAGE_TYPES: Mapping[int, str] = {
    0: "default",
    19: "reply",
    20: "chat_input_command",
    23: "context_menu_command",
}

# https://discord.com/developers/docs/reference#message-formatting-formats
_MENTION = re.compile(r"<(@!?|@&|#)(\d+)>")

Json = Mapping[str, Any]


def items(value: Any) -> list[Json]:
    """A JSON list of objects, or [] when the field is missing or null."""
    return cast(list[Json], value) if isinstance(value, list) else []


def obj(value: Any) -> Json:
    """A JSON object, or {} when the field is missing or null."""
    return cast(Json, value) if isinstance(value, Mapping) else {}


@dataclass(frozen=True)
class Container:
    """A channel or thread, as a record's container.

    `parent_id` is a thread's channel, or a channel's category: the next level
    up in the server's own structure.
    """

    id: str
    name: str
    parent_id: str | None
    type: int

    @classmethod
    def from_channel(cls, channel: Json) -> "Container":
        return cls(
            id=str(channel["id"]),
            name=clean_name(channel.get("name")) or str(channel["id"]),
            parent_id=str(channel["parent_id"]) if channel.get("parent_id") else None,
            type=int(channel.get("type", TEXT)),
        )

    def as_record(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "parent_id": self.parent_id}


# https://discord.com/developers/docs/topics/permissions
_ADMINISTRATOR = 1 << 3
_VIEW_CHANNEL = 1 << 10


@dataclass
class Names:
    """What a server calls its roles, channels and threads, by ID.

    Discord lists every channel, private ones included, whoever asks. A private
    channel's name must not reach the text of a channel others can read, so
    `channel` names only what everyone in the server can see, and what is read.
    """

    guild_id: str
    channel_ids: Collection[str] | None = None
    """The channels chosen to be read; None for every one the bot can view."""
    roles: dict[str, Json] = field(default_factory=dict)
    channels: dict[str, Json] = field(default_factory=dict)
    bot: Json | None = None
    """The bot's own membership; None when it couldn't be read."""

    def add_role(self, role: Json) -> None:
        self.roles[str(role["id"])] = role

    def add_channel(self, channel: Json) -> None:
        self.channels[str(channel["id"])] = channel

    def role(self, role_id: str) -> str | None:
        """A role's name, or None if it isn't known."""
        return clean_name(self.roles.get(role_id, {}).get("name"))

    def channel(self, channel_id: str) -> str | None:
        """A channel's or thread's name, or None if it isn't known or is private."""
        found = self.channels.get(channel_id)
        if found is None:
            return None
        home = found
        if found.get("type") in THREAD_TYPES:
            # A thread has no permissions of its own: its channel's apply.
            parent = self.channels.get(str(found.get("parent_id")))
            if parent is None:
                return None
            home = parent
        public = found.get("type") != PRIVATE_THREAD and self._can_view(home, None)
        return clean_name(found.get("name")) if public or self._read(home) else None

    def _read(self, channel: Json) -> bool:
        """Whether the channel is one being read."""
        if self.channel_ids is not None:
            return str(channel["id"]) in self.channel_ids
        return (
            channel.get("type") in EXPORTABLE_TYPES
            and self.bot is not None
            and self._can_view(channel, self.bot)
        )

    def _can_view(self, channel: Json, member: Json | None) -> bool:
        """Whether a member, or with None everyone in the server, sees the channel.

        A role that isn't known grants nothing.
        """
        held = {str(role) for role in (member or {}).get("roles") or ()}
        allowed = 0
        # The @everyone role has the server's own ID.
        for role_id in {self.guild_id, *held}:
            allowed |= int(self.roles.get(role_id, {}).get("permissions") or 0)
        if allowed & _ADMINISTRATOR:
            return True
        overwrites = {
            str(o["id"]): o for o in items(channel.get("permission_overwrites"))
        }
        member_id = str(obj((member or {}).get("user")).get("id"))
        # Discord applies @everyone's, then the roles' together, then the member's.
        for ids in ({self.guild_id}, held, {member_id}):
            applied = [overwrites[i] for i in ids if i in overwrites]
            for overwrite in applied:
                allowed &= ~int(overwrite.get("deny") or 0)
            for overwrite in applied:
                allowed |= int(overwrite.get("allow") or 0)
        return bool(allowed & _VIEW_CHANNEL)


def clean_name(value: Any) -> str | None:
    """A usable display name: NUL-free, trimmed, at most 512 characters."""
    if not isinstance(value, str):
        return None
    name = value.replace("\x00", "").strip()
    return name[:MAX_NAME] or None


def display_name(user: Json, member: Json | None = None) -> str:
    """The name the server shows: nickname, then global display name, then username."""
    for candidate in (
        (member or {}).get("nick"),
        user.get("global_name"),
        user.get("username"),
    ):
        name = clean_name(candidate)
        if name:
            return name
    return str(user["id"])


def is_bot(message_or_user: Json) -> bool:
    """A bot account, or a message posted through a webhook."""
    if message_or_user.get("webhook_id"):
        return True
    author = obj(message_or_user.get("author", message_or_user))
    return bool(author.get("bot") or author.get("system"))


def account(
    user: Json, member: Json | None = None, *, bot: bool = False
) -> dict[str, Any]:
    """What an export keeps about one Discord account, for identity checks."""
    return {
        "id": str(user["id"]),
        "username": user.get("username"),
        "global_name": user.get("global_name"),
        "nick": (member or {}).get("nick"),
        "display_name": display_name(user, member),
        "bot": bot or bool(user.get("bot") or user.get("system")),
    }


def _person(
    user: Json, members: Mapping[str, Json], *, bot: bool = False
) -> dict[str, Any]:
    """An author or participant; `bot` only when the account is one."""
    user_id = str(user["id"])
    member = members.get(user_id)
    name = display_name(user, member)
    person: dict[str, Any] = {"id": user_id, "name": name}
    # The username is the handle; the other names the account goes by are
    # aliases. Ingest uses them only to suggest which accounts are one person.
    if handle := clean_name(user.get("username")):
        person["handle"] = handle
    aliases = [
        alias
        for candidate in ((member or {}).get("nick"), user.get("global_name"))
        if (alias := clean_name(candidate)) and alias not in (name, handle)
    ]
    if aliases:
        person["aliases"] = list(dict.fromkeys(aliases))
    if bot or is_bot(user):
        person["bot"] = True
    return person


def _component_text(components: list[Json]) -> list[str]:
    """Text Display components' text, read through containers and sections."""
    lines: list[str] = []
    for component in components:
        if component.get("type") == 10 and isinstance(component.get("content"), str):
            lines.append(component["content"])
        lines.extend(_component_text(items(component.get("components"))))
    return lines


def _body(message: Json) -> str:
    """Everything a message (or a forwarded snapshot of one) says, as text.

    The text as written, then embed titles, descriptions and fields, text
    components, and a note for each attachment, sticker and poll.
    """
    lines: list[str] = []
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        lines.append(content)
    for embed in items(message.get("embeds")):
        parts = [embed.get("title"), embed.get("description")]
        for embed_field in items(embed.get("fields")):
            parts.append(
                f"{embed_field.get('name', '')}: {embed_field.get('value', '')}"
            )
        text = "\n".join(p for p in parts if isinstance(p, str) and p.strip())
        if text:
            lines.append(text)
    lines.extend(_component_text(items(message.get("components"))))
    for attachment in items(message.get("attachments")):
        lines.append(f"[attachment: {attachment.get('filename', 'file')}]")
    for sticker in items(message.get("sticker_items")):
        lines.append(f"[sticker: {sticker.get('name', 'sticker')}]")
    question = obj(obj(message.get("poll")).get("question")).get("text")
    if isinstance(question, str) and question:
        lines.append(f"[poll: {question}]")
    return "\n".join(lines)


def _snapshots(message: Json) -> list[Json]:
    """The forwarded messages a message carries, if it is a forward."""
    return [obj(s.get("message")) for s in items(message.get("message_snapshots"))]


def message_url(guild_id: str, channel_id: str, message_id: str) -> str:
    """The link to a message; a thread's messages are in the thread's own ID."""
    return f"https://discord.com/channels/{guild_id}/{channel_id}/{message_id}"


def shared_files(message: Json) -> list[SharedFile]:
    """The files attached to a message, not those of a message it forwards:
    Discord doesn't say whose they are."""
    return [
        SharedFile(
            source_id=f"{message['id']}:attachment:{attachment['id']}",
            name=clean_name(attachment.get("filename")) or "file",
            url=str(attachment["url"]) if attachment.get("url") else None,
            size=size if isinstance(size := attachment.get("size"), int) else None,
            content_type=attachment.get("content_type"),
        )
        for attachment in items(message.get("attachments"))
        if attachment.get("id")
    ]


def _with_names(
    text: str, people: Mapping[str, str], members: Mapping[str, Json], names: Names
) -> str:
    """The text with its mentions of people, roles and channels as names.

    A person nothing here knows is `@user-<id>`; a role or channel `names` doesn't
    name stays as sent.
    """

    def name(mention: re.Match[str]) -> str | None:
        kind, found_id = mention.groups()
        if kind == "#":
            channel = names.channel(found_id)
            return f"#{channel}" if channel else None
        if kind == "@&":
            role = names.role(found_id)
            return f"@{role.removeprefix('@')}" if role else None
        person = people.get(found_id)
        if person is None and (member := members.get(found_id)) is not None:
            person = display_name(obj(member.get("user")) or {"id": found_id}, member)
        return f"@{person or f'user-{found_id}'}"

    return write_names(text, _MENTION, name)


def to_record(
    message: Json,
    container: Container,
    guild_id: str,
    members: Mapping[str, Json],
    names: Names | None = None,
) -> dict[str, Any] | None:
    """One Discord message as an ingest record, or None if it isn't one.

    None for system notices and for messages with nothing to keep. A forward's
    author is whoever forwarded it; the forwarded text follows a
    `[forwarded message]` line (Discord doesn't say who wrote the original).
    """
    message_type = int(message.get("type", 0))
    if message_type not in MESSAGE_TYPES:
        return None
    sections = [_body(message)]
    snapshots = _snapshots(message)
    for snapshot in snapshots:
        forwarded = _body(snapshot)
        if forwarded:
            sections.append(f"[forwarded message]\n{forwarded}")
    text = "\n".join(part for part in sections if part)
    if not text:
        return None

    message_id = str(message["id"])
    metadata: dict[str, Any] = {
        "url": message_url(guild_id, container.id, message_id),
        "discord_message_id": message_id,
        "discord_message_type": MESSAGE_TYPES[message_type],
    }

    # A webhook's author is a bot too, though its user object doesn't say so.
    author_person = _person(obj(message["author"]), members, bot=is_bot(message))
    # Each named account with whether its message says it's a bot: a mention
    # names a user, but a replied-to message may have come through a webhook.
    named: list[tuple[Json, bool]] = [
        (user, False) for user in items(message.get("mentions"))
    ]
    for snapshot in snapshots:
        named.extend((user, False) for user in items(snapshot.get("mentions")))
    replied = obj(message.get("referenced_message"))
    replied_author = obj(replied.get("author"))
    if replied_author:
        named.append((replied_author, is_bot(replied)))
    # One entry per account, in the order first named; any mention that says
    # it's a bot marks it.
    by_id: dict[str, dict[str, Any]] = {}
    for user, bot in named:
        person = _person(user, members, bot=bot)
        if person["id"] == author_person["id"]:
            continue
        kept = by_id.setdefault(person["id"], person)
        if person.get("bot"):
            kept["bot"] = True
    participants = list(by_id.values())

    # The names in the text are the participants' own, so the two always match.
    people = {p["id"]: p["name"] for p in (author_person, *participants)}
    text = _with_names(text, people, members, names or Names(guild_id))
    if len(text) > MAX_CONTENT:
        text = text[:MAX_CONTENT]
        metadata["truncated"] = True
    if len(participants) > MAX_PARTICIPANTS:
        metadata["participants_dropped"] = len(participants) - MAX_PARTICIPANTS
        participants = participants[:MAX_PARTICIPANTS]

    reference = obj(message.get("message_reference"))
    if message_type == 19 and reference.get("message_id"):
        metadata["reply_to"] = str(reference["message_id"])
    if snapshots:
        metadata["forwarded"] = True
        if reference.get("message_id"):
            metadata["forwarded_from"] = str(reference["message_id"])
    attachments = [
        str(a["filename"])
        for a in items(message.get("attachments"))
        if a.get("filename")
    ]
    if attachments:
        metadata["attachments"] = attachments

    return {
        "source": SOURCE,
        "source_instance": guild_id,
        "source_id": message_id,
        "created_at": message["timestamp"],
        "revised_at": message.get("edited_timestamp"),
        "container": container.as_record(),
        "author": author_person,
        "participants": participants,
        "content": text,
        "metadata": metadata,
    }
