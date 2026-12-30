"""Slack Web API objects to Honcho ingest records.

Pure functions over the JSON Slack's Web API returns, so they can be tested
without a workspace. A record keeps what the source sent: the message text, with
mentions written as the names Slack shows and links as their addresses, its
timestamps, the channel it was posted in, its author and the people it names, and
a link back to it. A text file attached to it is a record of its own
(`shared_files`). A thread's replies stay in their channel: each carries
`metadata.reply_to` and `metadata.thread`, the parent's `source_id`, so the
conversation around a bot can still be told apart.
"""

import datetime
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, cast

from honcho_connector_common.files import SharedFile
from honcho_connector_common.mentions import write_names

SOURCE = "slack"

# The ingest API's limits, so one message can't get a whole batch refused.
MAX_NAME = 512
MAX_CONTENT = 25_000
MAX_PARTICIPANTS = 100
MAX_ALIASES = 10

# Message subtypes that carry what someone wrote. The rest (joins, topic and
# name changes, pins, a deleted thread parent's tombstone) are notices and
# aren't records. A message without a subtype is an ordinary one.
# https://docs.slack.dev/reference/events/message#subtypes
MESSAGE_SUBTYPES = frozenset(
    {"bot_message", "file_share", "me_message", "thread_broadcast"}
)

SLACKBOT = "USLACKBOT"
_MENTION = re.compile(r"<@([UW][A-Z0-9]+)(?:\|[^>]*)?>")
# The same, with channels and user groups, and the label each may carry.
# https://docs.slack.dev/messaging/formatting-message-text
_REFERENCE = re.compile(r"<(@|#|!subteam\^)([A-Z0-9]+)(?:\|([^>]*))?>")

Json = Mapping[str, Any]


def items(value: Any) -> list[Json]:
    """A JSON list of objects, or [] when the field is missing or null."""
    return cast(list[Json], value) if isinstance(value, list) else []


def obj(value: Any) -> Json:
    """A JSON object, or {} when the field is missing or null."""
    return cast(Json, value) if isinstance(value, Mapping) else {}


def ts_key(ts: Any) -> Decimal:
    """A message timestamp as a number, for ordering: Slack's `ts` is a string.

    Raises:
        ValueError: `ts` isn't a Slack timestamp.
    """
    try:
        return Decimal(str(ts))
    except InvalidOperation:
        raise ValueError(f"not a Slack timestamp: {ts!r}") from None


def ts_time(ts: Any) -> datetime.datetime:
    """When a Slack timestamp was made, in UTC."""
    return datetime.datetime.fromtimestamp(float(ts_key(ts)), datetime.UTC)


def source_id(channel_id: str, ts: Any) -> str:
    """A message's ID in the workspace: a `ts` is unique only within its channel."""
    return f"{channel_id}:{ts}"


@dataclass(frozen=True)
class Container:
    """A channel, as a record's container."""

    id: str
    name: str
    private: bool = False
    archived: bool = False

    @classmethod
    def from_channel(cls, channel: Json) -> "Container":
        return cls(
            id=str(channel["id"]),
            name=clean_name(channel.get("name")) or str(channel["id"]),
            private=bool(channel.get("is_private")),
            archived=bool(channel.get("is_archived")),
        )

    def as_record(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name}


def clean_name(value: Any) -> str | None:
    """A usable display name: NUL-free, trimmed, at most 512 characters."""
    if not isinstance(value, str):
        return None
    name = value.replace("\x00", "").strip()
    return name[:MAX_NAME] or None


def is_bot_user(user: Json) -> bool:
    """A bot, an app's own user, or Slackbot."""
    return bool(
        user.get("is_bot") or user.get("is_app_user") or user.get("id") == SLACKBOT
    )


def is_bot_message(message: Json) -> bool:
    """A message an app or integration posted."""
    return bool(message.get("bot_id")) or message.get("subtype") == "bot_message"


def person(user: Json, *, bot: bool = False) -> dict[str, Any]:
    """An account as a record's author or participant.

    The name is the one Slack shows: the display name, else the real name, else
    the username. The username is the handle, and the other names the account
    goes by are aliases; the profile email lets ingest link the account to the
    same person on other sources.
    """
    profile = obj(user.get("profile"))
    uid = str(user["id"])
    handle = clean_name(user.get("name"))
    names = [
        clean_name(profile.get("display_name")),
        clean_name(profile.get("real_name")) or clean_name(user.get("real_name")),
        handle,
    ]
    name = next((n for n in names if n), uid)
    found: dict[str, Any] = {"id": uid, "name": name}
    if handle:
        found["handle"] = handle
    aliases = [n for n in names[:2] if n and n not in (name, handle)]
    if aliases:
        found["aliases"] = list(dict.fromkeys(aliases))[:MAX_ALIASES]
    email = profile.get("email")
    if isinstance(email, str) and "@" in email:
        found["email"] = email.strip().lower()
    if bot or is_bot_user(user):
        found["bot"] = True
    return found


def account(user: Json, *, bot: bool = False) -> dict[str, Any]:
    """What an export keeps about one Slack account, for identity checks."""
    profile = obj(user.get("profile"))
    return {
        "id": str(user["id"]),
        "username": user.get("name"),
        "real_name": profile.get("real_name") or user.get("real_name"),
        "display_name": person(user)["name"],
        "bot": bot or is_bot_user(user),
        "deleted": bool(user.get("deleted")),
    }


def _bot_author(message: Json, bots: Mapping[str, Json]) -> dict[str, Any]:
    """The author of a message an integration posted without a user of its own."""
    bot_id = str(message.get("bot_id") or "bot")
    bot = bots.get(bot_id, {})
    name = (
        clean_name(message.get("username"))
        or clean_name(bot.get("name"))
        or clean_name(obj(message.get("bot_profile")).get("name"))
        or bot_id
    )
    return {"id": bot_id, "name": name, "bot": True}


def _is_preview(attachment: Json) -> bool:
    """A preview Slack or an app unfurled from a link in the message: the
    linked page's words, not the author's. The link itself stays in the text.
    A shared or forwarded message also carries `from_url` (its permalink), but
    its text is what was shared, so it is kept."""
    if attachment.get("is_share") or attachment.get("is_msg_unfurl"):
        return False
    return bool(
        attachment.get("from_url")
        or attachment.get("original_url")
        or attachment.get("is_app_unfurl")
    )


def _attachment_text(attachment: Json) -> str:
    parts = [
        attachment.get("pretext"),
        attachment.get("title"),
        attachment.get("text"),
    ]
    for item in items(attachment.get("fields")):
        parts.append(f"{item.get('title', '')}: {item.get('value', '')}")
    text = "\n".join(p for p in parts if isinstance(p, str) and p.strip())
    if text:
        return text
    blocks = _block_text(items(attachment.get("blocks")))
    if blocks:
        return "\n".join(blocks)
    fallback = attachment.get("fallback")
    return fallback if isinstance(fallback, str) else ""


def _inline(elements: list[Json]) -> str:
    """A rich text paragraph's pieces, written the way a message's `text` is,
    escaped as Slack escapes it."""
    out: list[str] = []
    for element in elements:
        kind = element.get("type")
        if kind == "text" and isinstance(element.get("text"), str):
            out.append(_escape(element["text"]))
        elif kind == "link":
            label, url = element.get("text"), element.get("url")
            label = label if isinstance(label, str) else ""
            out.append(
                _link_text(_escape(str(url)), _escape(label)) if url else _escape(label)
            )
        elif kind == "user" and element.get("user_id"):
            out.append(f"<@{element['user_id']}>")
        elif kind == "channel" and element.get("channel_id"):
            out.append(f"<#{element['channel_id']}>")
        elif kind == "usergroup" and element.get("usergroup_id"):
            out.append(f"<!subteam^{element['usergroup_id']}>")
        elif kind == "broadcast" and element.get("range"):
            out.append(f"<!{element['range']}>")
        elif kind == "emoji" and element.get("name"):
            out.append(f":{element['name']}:")
    return "".join(out)


def _rich_text(elements: list[Json]) -> str:
    """A rich text block: each paragraph, quote, code block or list item a line."""
    lines: list[str] = []
    for element in elements:
        if element.get("type") == "rich_text_list":
            ordered = element.get("style") == "ordered"
            # A sub-list splits an ordered list; Slack gives the rest an offset.
            first = int(element.get("offset") or 0) + 1
            lines.extend(
                f"{f'{n}.' if ordered else '-'} {_inline(items(item.get('elements')))}"
                for n, item in enumerate(items(element.get("elements")), start=first)
            )
        else:
            lines.append(_inline(items(element.get("elements"))))
    return "\n".join(line for line in lines if line)


def _text_object(text: Json) -> str | None:
    """A block's text object as a message's `text` is written: Slack escapes
    `mrkdwn` text, not `plain_text`."""
    value = text.get("text")
    if not isinstance(value, str):
        return None
    return value if text.get("type") == "mrkdwn" else _escape(value)


def _block_text(blocks: list[Json]) -> list[str]:
    """Rich text, section and header text, for a message whose `text` is empty."""
    lines: list[str] = []
    for block in blocks:
        kind = block.get("type")
        if kind == "rich_text":
            lines.append(_rich_text(items(block.get("elements"))))
            continue
        text = _text_object(obj(block.get("text")))
        if kind in ("section", "header") and text is not None:
            lines.append(text)
        for item in items(block.get("fields")):
            if (text := _text_object(item)) is not None:
                lines.append(text)
    return [line for line in lines if line.strip()]


def _body(message: Json) -> str:
    """Everything a message says, as text, escaped as Slack escapes a message's.

    The text as written (or, when empty, its blocks' text), then attachments'
    text, leaving out link previews, and a note for each file. What Slack sends
    unescaped (rich text, plain text, file names) is escaped here, so `_readable`
    undoes the escapes of the whole and markup is only what Slack wrote as markup.
    """
    lines: list[str] = []
    text = message.get("text")
    if isinstance(text, str) and text.strip():
        lines.append(text)
    else:
        lines.extend(_block_text(items(message.get("blocks"))))
    for attachment in items(message.get("attachments")):
        if _is_preview(attachment):
            continue
        body = _attachment_text(attachment)
        if body:
            lines.append(body)
    for file in items(message.get("files")):
        name = clean_name(file.get("name")) or clean_name(file.get("title"))
        lines.append(f"[file: {_escape(name or 'file')}]")
    return "\n".join(lines)


def mentioned(message: Json) -> list[str]:
    """The user IDs a message names, in its text, blocks or attachments, in the
    order first named."""
    return list(dict.fromkeys(_MENTION.findall(_body(message))))


def permalink(workspace_url: str, channel_id: str, ts: str, thread_ts: Any) -> str:
    """The link Slack's "Copy link" gives; a reply's also names its thread."""
    link = f"{workspace_url.rstrip('/')}/archives/{channel_id}/p{ts.replace('.', '')}"
    if thread_ts is not None and str(thread_ts) != ts:
        link += f"?thread_ts={thread_ts}&cid={channel_id}"
    return link


def shared_files(message: Json, channel_id: str) -> list[SharedFile]:
    """The files a message shares, but not ones deleted since."""
    return [
        SharedFile(
            source_id=f"{source_id(channel_id, message['ts'])}:file:{file['id']}",
            name=clean_name(file.get("name"))
            or clean_name(file.get("title"))
            or "file",
            url=str(file["url_private"]) if file.get("url_private") else None,
            size=size if isinstance(size := file.get("size"), int) else None,
            content_type=file.get("mimetype"),
        )
        for file in items(message.get("files"))
        if file.get("id") and file.get("mode") != "tombstone"
    ]


def _with_names(
    text: str, users: Mapping[str, Json], channels: Mapping[str, str]
) -> str:
    """The text with its mentions of people, channels and user groups as names.

    A person Slack doesn't know is `@user-<id>`, or the label the mention came
    with; a channel or group nothing here names stays as sent.
    """

    def name(mention: re.Match[str]) -> str | None:
        kind, found_id, label = mention.groups()
        label = clean_name(label)
        # Names from Slack's lists are plain text; the text around them, and a
        # label written in the markup, are escaped.
        if kind == "#":
            known = channels.get(found_id)
            channel = _escape(known) if known else label
            return f"#{channel.removeprefix('#')}" if channel else None
        if kind == "@":
            user = users.get(found_id)
            if user:
                label = _escape(person(user)["name"])
            else:
                label = label or f"user-{found_id}"
        return f"@{label.removeprefix('@')}" if label else None

    return write_names(text, _REFERENCE, name)


# Slack's link markup: `<https://…>`, or `<https://…|label>` with the text shown.
# Slack's link markup: `<scheme:…>`, or `<scheme:…|label>` with the text shown, for
# any scheme (`https:`, `mailto:`, `tel:`, `slack:`). A mention (`<@U1>`), a
# channel (`<#C1>`) or `<!here>` starts with no scheme.
_LINK = re.compile(r"<([a-z][a-z0-9+.-]*:[^|>\s]+)(?:\|([^>]*))?>", re.IGNORECASE)
# The only characters Slack escapes in a message's text; `&amp;` last, so
# `&amp;lt;` (an escaped `&lt;`) stays `&lt;`.
_ESCAPES = (("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&"))


def _escape(text: str) -> str:
    """Text as Slack escapes it in a message's `text`."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _link(match: re.Match[str]) -> str:
    return _link_text(match.group(1), match.group(2) or "")


def _link_text(url: str, label: str) -> str:
    """A link as its address, and its label too when the label says more.

    A label that is the address (with or without its scheme, in any case), or
    the start of it cut short with "…" as Slack shows a long one, adds nothing.
    """
    label = label.strip()
    if url.casefold().startswith("mailto:"):
        url = url[len("mailto:") :]
    bare = re.sub(r"^[a-z]+://(www\.)?", "", url, flags=re.IGNORECASE)
    addresses = (url.casefold().rstrip("/"), bare.casefold().rstrip("/"))
    shown = label.casefold().rstrip("/")
    cut = shown.removesuffix("…").removesuffix("...")
    if (
        not shown
        or shown in addresses
        or (cut != shown and any(a.startswith(cut) for a in addresses))
    ):
        return url
    return f"{label} ({url})"


def _readable(text: str, users: Mapping[str, Json], channels: Mapping[str, str]) -> str:
    """The text with links as addresses, mentions as names, and escapes undone.

    Links go first, so a mention beside one is spaced apart from it, and escapes
    last, so text written as `&lt;@U123&gt;` reads as typed and is never taken
    for markup.
    """
    text = _with_names(write_names(text, _LINK, _link), users, channels)
    for escaped, character in _ESCAPES:
        text = text.replace(escaped, character)
    return text


def to_record(
    message: Json,
    container: Container,
    team_id: str,
    users: Mapping[str, Json],
    bots: Mapping[str, Json] | None = None,
    *,
    channels: Mapping[str, str] | None = None,
    workspace_url: str | None = None,
) -> dict[str, Any] | None:
    """One Slack message as an ingest record, or None if it isn't one.

    None for notices and for messages with nothing to keep. An account `users`
    doesn't have is named by its ID. `channels` are the names of the channels a
    message may mention, by ID, and `workspace_url` (`https://acme.slack.com/`)
    is what its link is built on; without it a record has no link.
    """
    subtype = message.get("subtype")
    if subtype is not None and subtype not in MESSAGE_SUBTYPES:
        return None
    text = _body(message)
    if not text:
        return None
    ts = str(message["ts"])
    thread_ts = message.get("thread_ts")
    metadata: dict[str, Any] = {}
    if workspace_url:
        metadata["url"] = permalink(workspace_url, container.id, ts, thread_ts)
    metadata["slack_channel_id"] = container.id
    metadata["slack_ts"] = ts
    if subtype is not None:
        metadata["slack_subtype"] = subtype
    text = _readable(text, users, channels or {})
    if len(text) > MAX_CONTENT:
        text = text[:MAX_CONTENT]
        metadata["truncated"] = True

    def known(uid: str, *, bot: bool = False) -> dict[str, Any]:
        user = users.get(uid)
        if user is not None:
            return person(user, bot=bot)
        unknown: dict[str, Any] = {"id": uid, "name": uid}
        if bot:
            unknown["bot"] = True
        return unknown

    user_id = message.get("user")
    if isinstance(user_id, str) and user_id:
        # An account's own flag decides; `bot_id` also appears on what a person
        # posts through an app, so it counts only for an account Slack can't show.
        author = known(user_id, bot=is_bot_message(message) and user_id not in users)
    else:
        author = _bot_author(message, bots or {})

    named = mentioned(message)
    if thread_ts is not None and str(thread_ts) != ts:
        # A reply: in its channel's session, linked to the thread's parent.
        parent = source_id(container.id, thread_ts)
        metadata["reply_to"] = parent
        metadata["thread"] = parent
        parent_user = message.get("parent_user_id")
        if isinstance(parent_user, str) and parent_user:
            named.append(parent_user)
        if subtype == "thread_broadcast":
            metadata["broadcast"] = True
    # A thread's parent stays in the channel's conversation: its replies name it
    # through `reply_to` and `thread`, and top-level answers to it have neither.

    by_id: dict[str, dict[str, Any]] = {}
    for uid in named:
        if uid != author["id"]:
            by_id.setdefault(uid, known(uid))
    participants = list(by_id.values())
    if len(participants) > MAX_PARTICIPANTS:
        metadata["participants_dropped"] = len(participants) - MAX_PARTICIPANTS
        participants = participants[:MAX_PARTICIPANTS]

    files = [
        name
        for file in items(message.get("files"))
        if (name := clean_name(file.get("name")) or clean_name(file.get("title")))
    ]
    if files:
        metadata["files"] = files

    edited = obj(message.get("edited")).get("ts")
    return {
        "source": SOURCE,
        "source_instance": team_id,
        "source_id": source_id(container.id, ts),
        "created_at": ts_time(ts).isoformat(),
        "revised_at": ts_time(edited).isoformat() if edited else None,
        "container": container.as_record(),
        "author": author,
        "participants": participants,
        "content": text,
        "metadata": metadata,
    }


def delete_record(team_id: str, record_id: str) -> dict[str, Any]:
    """The ingest record that deletes one sent before, by its `source_id`."""
    return {
        "op": "delete",
        "source": SOURCE,
        "source_instance": team_id,
        "source_id": record_id,
    }
