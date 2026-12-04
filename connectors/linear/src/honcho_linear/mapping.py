"""Linear GraphQL objects to Honcho ingest records.

Pure functions over the JSON Linear's GraphQL API returns, so they can be
tested without a workspace. A team is one container, so one session: each
record opens with a line naming the issue it belongs to, and carries the issue
in metadata (`thread`), which scopes who a mention is talking to.

Who wrote a record: a Linear user (an app user, such as an agent, is a bot),
else the person outside Linear it came from (a Slack or email requester, whom
Linear keeps as an external user), else the integration that wrote it (Linear's
`botActor`, a bot).
"""

import datetime
import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

SOURCE = "linear"

# The ingest API's limits, so one item can't get a whole batch refused.
MAX_NAME = 512
MAX_CONTENT = 25_000
MAX_PARTICIPANTS = 100

Json = Mapping[str, Any]
Person = dict[str, Any]
Resolve = Callable[[str], Person | None]

_HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")
_BLANK_RUNS = re.compile(r"\n{3,}")
_FENCED = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_INLINE_CODE = re.compile(r"`[^`\n]*`")
# A mention as Linear writes it in markdown: a link to the person's profile,
# `https://linear.app/<workspace>/profiles/<name>`, or a bare `@name`.
_PROFILE = re.compile(r"https://linear\.app/[\w-]+/profiles/([\w.-]+)")
_EMAIL_LIKE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_AT = re.compile(r"(?<![\w`/.@])@([\w][\w.-]{0,63})(?<![.-])")


def items(value: Any) -> list[Json]:
    """A JSON list of objects, or [] when the field is missing or null."""
    return cast(list[Json], value) if isinstance(value, list) else []


def obj(value: Any) -> Json:
    """A JSON object, or {} when the field is missing or null."""
    return cast(Json, value) if isinstance(value, Mapping) else {}


def nodes(connection: Any) -> list[Json]:
    """A GraphQL connection's nodes, skipping nulls."""
    return [n for n in items(obj(connection).get("nodes")) if n]


def clean(text: Any) -> str:
    """The text a person wrote, without HTML comments, NULs or blank runs."""
    t = text if isinstance(text, str) else ""
    t = _HTML_COMMENT.sub("", t)
    t = t.replace("\x00", "").replace("\r\n", "\n")
    return _BLANK_RUNS.sub("\n\n", t).strip()


def clean_name(value: Any) -> str | None:
    """A usable display name: NUL-free, trimmed, at most 512 characters."""
    if not isinstance(value, str):
        return None
    name = value.replace("\x00", "").strip()
    return name[:MAX_NAME] or None


def mentions(text: str) -> list[str]:
    """The names a text mentions, outside code, in the order first named.

    Both forms Linear writes: a profile link, and a bare `@name`. They're
    resolved against the workspace's users, so a bare `@word` that names no
    one is dropped there.
    """
    prose = _INLINE_CODE.sub("", _FENCED.sub("", text))
    found: list[tuple[int, str]] = [
        (m.start(), m.group(1)) for m in _PROFILE.finditer(prose)
    ]
    without_links = _PROFILE.sub(" ", prose)
    found += [(m.start(), m.group(1)) for m in _AT.finditer(without_links)]
    seen: dict[str, str] = {}
    for _, name in sorted(found):
        seen.setdefault(name.casefold(), name)
    return list(seen.values())


def _email(value: Any) -> str | None:
    if isinstance(value, str) and "@" in value:
        return value.strip().lower() or None
    return None


def _person_name(node: Json) -> str | None:
    """A person's name: the full name, or the display name when the full name
    is missing or is just an email address (Linear's default for someone who
    never set one)."""
    name = clean_name(node.get("name"))
    if name is None or _EMAIL_LIKE.fullmatch(name):
        return clean_name(node.get("displayName")) or name
    return name


def user(node: Any) -> Person | None:
    """A Linear user: its ID, its full name as the name.

    The display name (Linear's @-handle) is the handle, and the email lets
    ingest suggest the same person in other sources (it keeps only a digest).
    An app user, such as an agent or an integration's user, is a bot, named by
    its handle: people @-mention it by its handle, and the bot filter knows a
    bot was mentioned by `@` and its name.
    """
    node = obj(node)
    name = _person_name(node)
    if node.get("app"):
        name = clean_name(node.get("displayName")) or name
    if name is None or not node.get("id"):
        return None
    found: Person = {"id": str(node["id"]), "name": name}
    handle = clean_name(node.get("displayName"))
    if handle:
        found["handle"] = handle
        if handle != name:
            found["aliases"] = [handle]
    email = _email(node.get("email"))
    if email:
        found["email"] = email
    if node.get("app"):
        found["bot"] = True
    return found


def external_user(node: Any) -> Person | None:
    """A person outside Linear whose words Linear synced in (from Slack, email).

    A person, not a bot: the words are theirs. Kept apart from Linear users by
    an `external:` ID prefix.
    """
    node = obj(node)
    name = _person_name(node)
    if name is None or not node.get("id"):
        return None
    found: Person = {"id": f"external:{node['id']}", "name": name}
    display = clean_name(node.get("displayName"))
    if display and display != name:
        found["aliases"] = [display]
    email = _email(node.get("email"))
    if email:
        found["email"] = email
    return found


def bot_actor(node: Any) -> Person | None:
    """The integration that wrote something (Linear's `botActor`): a bot.

    Named by what Linear shows (`GitHub`, `Sentry`). Its ID is the actor's
    category (`integration`, `import`), the service (`subType`), and the actor's
    own ID; without a service or an ID, its name: two integrations Linear gives
    no ID never share one.
    """
    node = obj(node)
    kind = clean_name(node.get("type"))
    if kind is None:
        return None
    name = clean_name(node.get("name")) or clean_name(node.get("subType")) or kind
    sub_type = clean_name(node.get("subType"))
    actor_id = clean_name(node.get("id"))
    parts = [kind, sub_type, actor_id] if sub_type or actor_id else [kind, name]
    return {
        "id": "bot:" + ":".join(p for p in parts if p),
        "name": name,
        "bot": True,
    }


def synced_from_github(node: Json) -> bool:
    """Whether Linear brought this in from GitHub.

    An issue created from a GitHub issue, a comment the GitHub integration
    wrote (a GitHub comment synced in, or the integration's own notice), or an
    issue or comment from a one-time GitHub import. The GitHub connector reads
    the originals with their real authors.
    """
    if str(node.get("integrationSourceType") or "").startswith("github"):
        return True
    actor = obj(node.get("botActor"))
    if str(actor.get("subType") or "").startswith("github"):
        return True
    return actor.get("type") == "import" and str(actor.get("name") or "").startswith(
        "GitHub"
    )


def author_of(node: Json, *, user_field: str, external_field: str) -> Person | None:
    """Who wrote an issue or a comment: a user, else an external user, else a bot."""
    return (
        user(node.get(user_field))
        or external_user(node.get(external_field))
        or bot_actor(node.get("botActor"))
    )


def utc(timestamp: str) -> str:
    """A Linear timestamp in UTC, `2026-11-04T10:00:00.000Z`.

    Records are sorted by this text, so every timestamp is in one zone and one
    precision.
    """
    parsed = datetime.datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.UTC)
    moment = parsed.astimezone(datetime.UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


@dataclass(frozen=True)
class Team:
    """A team, as a record's container: one session per team."""

    id: str
    key: str
    name: str
    organization_id: str
    visibility: str = "public"

    @classmethod
    def from_node(cls, node: Json) -> "Team":
        visibility = str(node.get("visibility") or "").lower()
        if not visibility:
            visibility = "private" if node.get("private") else "public"
        return cls(
            id=str(node["id"]),
            key=str(node["key"]),
            name=clean_name(node.get("name")) or str(node["key"]),
            organization_id=str(obj(node.get("organization")).get("id") or ""),
            visibility=visibility,
        )

    @property
    def label(self) -> str:
        return self.key

    def as_container(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "parent_id": self.organization_id or None,
        }

    def metadata(self) -> dict[str, Any]:
        return {"team": self.key}


@dataclass(frozen=True)
class Project:
    """A project, as a record's container: one session per project.

    A project can belong to several teams; it's read with the first selected
    team that has it, and its session is its own.
    """

    id: str
    name: str
    url: str
    status: str
    organization_id: str

    @classmethod
    def from_node(cls, node: Json, organization_id: str) -> "Project":
        return cls(
            id=str(node["id"]),
            name=clean_name(node.get("name")) or str(node["id"]),
            url=str(node.get("url") or ""),
            status=str(obj(node.get("status")).get("type") or ""),
            organization_id=organization_id,
        )

    @property
    def label(self) -> str:
        return self.name

    def as_container(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "parent_id": self.organization_id or None,
        }

    def metadata(self) -> dict[str, Any]:
        return {"project": self.name, "project_id": self.id}


Place = Team | Project
"""Where a record lives: a team's session or a project's."""


@dataclass(frozen=True)
class Issue:
    """An issue, which every record about it names."""

    id: str
    identifier: str
    title: str
    url: str
    state: str
    state_type: str
    project: str | None
    parent: str | None

    @classmethod
    def from_node(cls, node: Json) -> "Issue":
        state = obj(node.get("state"))
        return cls(
            id=str(node["id"]),
            identifier=str(node["identifier"]),
            title=" ".join(str(node.get("title") or "").split()),
            url=str(node.get("url") or ""),
            state=str(state.get("name") or ""),
            state_type=str(state.get("type") or ""),
            project=clean_name(obj(node.get("project")).get("name")),
            parent=str(obj(node.get("parent")).get("identifier") or "") or None,
        )

    def metadata(self) -> dict[str, Any]:
        """The issue's identifier, its state at export time, and `thread`: the
        conversation inside the team's session, which scopes mentions."""
        found: dict[str, Any] = {
            "issue": self.identifier,
            "thread": f"issue:{self.id}",
            "state": self.state,
            "state_type": self.state_type,
        }
        if self.project:
            found["project"] = self.project
        if self.parent:
            found["parent_issue"] = self.parent
        return found


def _key(p: Person) -> str:
    return f"id:{p['id']}" if p.get("id") else f"name:{str(p['name']).casefold()}"


def _participants(
    text: str, author: Person | None, resolve: Resolve, *extra: Person | None
) -> tuple[list[Person], int]:
    """Who a record names: extra people first, then resolved mentions.

    One entry per account, never the author. Returns the list, cut at the
    ingest limit, and how many were dropped.
    """
    by_key: dict[str, Person] = {}
    author_key = _key(author) if author else None
    candidates = [*extra, *(resolve(name) for name in mentions(text))]
    for candidate in candidates:
        if candidate is None:
            continue
        key = _key(candidate)
        if key == author_key:
            continue
        by_key.setdefault(key, dict(candidate))
    found = list(by_key.values())
    return found[:MAX_PARTICIPANTS], max(0, len(found) - MAX_PARTICIPANTS)


def _record(
    place: Place,
    instance: str,
    *,
    source_id: str,
    created_at: str,
    revised_at: Any,
    author: Person | None,
    header: str,
    body: str,
    resolve: Resolve,
    metadata: dict[str, Any],
    extra: tuple[Person | None, ...] = (),
) -> dict[str, Any]:
    content = f"{header}\n{body}" if body else header
    if len(content) > MAX_CONTENT:
        content = content[:MAX_CONTENT]
        metadata["truncated"] = True
    participants, dropped = _participants(body, author, resolve, *extra)
    if dropped:
        metadata["participants_dropped"] = dropped
    return {
        "source": SOURCE,
        "source_instance": instance,
        "source_id": source_id,
        "created_at": utc(created_at),
        "revised_at": utc(revised_at) if isinstance(revised_at, str) else None,
        "container": place.as_container(),
        "author": author,
        "participants": participants,
        "content": content,
        "metadata": {**place.metadata(), **metadata},
    }


def issue_record(
    node: Json, issue: Issue, team: Team, instance: str, resolve: Resolve
) -> dict[str, Any]:
    """An issue's opening post: its identifier and title, then its description.

    `revised_at` is the issue's last update: Linear keeps no separate edit time
    for the title and description, and ingest takes a newer revision with the
    same text as unchanged.
    """
    author = author_of(node, user_field="creator", external_field="externalUserCreator")
    return _record(
        team,
        instance,
        source_id=str(node["id"]),
        created_at=str(node["createdAt"]),
        revised_at=node.get("updatedAt"),
        author=author,
        header=f"Opened {issue.identifier}: {issue.title}",
        body=clean(node.get("description")),
        resolve=resolve,
        metadata={"kind": "issue", "url": issue.url, **issue.metadata()},
        extra=(user(node.get("assignee")),),
    )


def _later(*moments: Any) -> str | None:
    """The latest of these Linear timestamps, or None if there are none."""
    found = [utc(m) for m in moments if isinstance(m, str) and m]
    return max(found) if found else None


def comment_record(
    node: Json,
    about: str,
    thread: dict[str, Any],
    place: Place,
    instance: str,
    resolve: Resolve,
    replied_to: Json | None = None,
    *,
    about_revised_at: str | None = None,
) -> dict[str, Any] | None:
    """A comment, or None if it has no text.

    `about` names what it's on (`ENG-12`, `a project update`) in its header;
    `thread` is that thing's metadata. `replied_to` is the comment it answers
    (the top of its thread), whose author becomes a participant.

    When `about` can change (an issue moved to another team gets a new
    identifier), `about_revised_at` is when what it names last changed: the
    comment's revision is the later of that and its own edit, so a comment
    whose header changed comes as a newer revision, not a conflict.
    """
    body = clean(node.get("body"))
    if not body:
        return None
    metadata: dict[str, Any] = {
        "kind": "comment",
        "url": str(node.get("url") or ""),
        **thread,
    }
    parent_id = obj(node.get("parent")).get("id")
    if parent_id:
        metadata["reply_to"] = str(parent_id)
    replied_author = (
        author_of(replied_to, user_field="user", external_field="externalUser")
        if replied_to
        else None
    )
    return _record(
        place,
        instance,
        source_id=str(node["id"]),
        created_at=str(node["createdAt"]),
        revised_at=_later(node.get("editedAt"), about_revised_at),
        author=author_of(node, user_field="user", external_field="externalUser"),
        header=f"Comment on {about}:",
        body=body,
        resolve=resolve,
        metadata=metadata,
        extra=(replied_author,),
    )


_HEALTH: Mapping[str, str] = {
    "onTrack": "on track",
    "atRisk": "at risk",
    "offTrack": "off track",
}


def project_update_record(
    node: Json, project: Project, instance: str, resolve: Resolve
) -> dict[str, Any] | None:
    """A project update: its health, then its text. None if it has no text."""
    body = clean(node.get("body"))
    if not body:
        return None
    health = _HEALTH.get(str(node.get("health") or ""), "")
    return _record(
        project,
        instance,
        source_id=str(node["id"]),
        created_at=str(node["createdAt"]),
        revised_at=node.get("editedAt"),
        author=user(node.get("user")),
        header="Project update" + (f" ({health}):" if health else ":"),
        body=body,
        resolve=resolve,
        metadata={
            "kind": "project_update",
            "url": str(node.get("url") or ""),
            "thread": f"update:{node['id']}",
            **({"health": health} if health else {}),
        },
    )


def update_thread(node: Json) -> dict[str, Any]:
    """What a comment on a project update carries: the update it's on."""
    return {"thread": f"update:{node['id']}", "project_update": str(node["id"])}


def document_thread(node: Json) -> dict[str, Any]:
    """What a comment on a document carries: the document it's on."""
    return {"thread": f"document:{node['id']}", "document_id": str(node["id"])}


_HEADING = re.compile(r"^#{1,6} ", re.MULTILINE)


def split_text(text: str, limit: int) -> list[str]:
    """Text cut into parts of at most `limit` characters.

    At headings where it can, then at blank lines, then at line ends, and only
    as a last resort mid-line. Parts keep their order; joined, they are the text
    less the whitespace at the cuts.
    """
    if len(text) <= limit:
        return [text]
    for pattern in (_HEADING, re.compile(r"\n\n"), re.compile(r"\n")):
        cuts = [m.start() for m in pattern.finditer(text) if m.start() > 0]
        best = [c for c in cuts if c <= limit]
        if best:
            cut = best[-1]
            head = text[:cut].strip()
            if head:
                return [head, *split_text(text[cut:].strip(), limit)]
    return [text[:limit], *split_text(text[limit:], limit)]


def version_of(text: str) -> str:
    """A short hash of a text: a document's version is its content."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _versioned(
    place: Place,
    instance: str,
    *,
    source_id: str,
    updated_at: str,
    author: Person | None,
    header: str,
    body: str,
    resolve: Resolve,
    metadata: dict[str, Any],
    extra: tuple[Person | None, ...] = (),
) -> list[dict[str, Any]]:
    """A document-like text as records of its current version.

    Living documents change often, and ingest refuses an edit once a workspace
    has derived. So each version is its own records: the source ID carries a
    hash of the text, an unchanged text is the same records, and a changed one
    adds a version beside the old one, dated when it was last updated. A text
    over the ingest limit is split into parts, each with the header.
    """
    version = version_of(f"{header}\n{body}")
    room = MAX_CONTENT - len(header) - 20
    parts = split_text(body, room) if body else [""]
    records: list[dict[str, Any]] = []
    for index, part in enumerate(parts, start=1):
        many = len(parts) > 1
        records.append(
            _record(
                place,
                instance,
                source_id=f"{source_id}:{version}" + (f":{index:03d}" if many else ""),
                created_at=updated_at,
                revised_at=None,
                author=author,
                header=f"{header} (part {index} of {len(parts)})" if many else header,
                body=part,
                resolve=resolve,
                metadata={
                    **metadata,
                    "version": version,
                    **({"part": index, "parts": len(parts)} if many else {}),
                },
                extra=extra,
            )
        )
    return records


def project_records(
    node: Json, project: Project, instance: str, resolve: Resolve
) -> list[dict[str, Any]]:
    """A project's overview: its name and summary, then its description."""
    summary = clean(node.get("description"))
    content = clean(node.get("content"))
    body = "\n\n".join(t for t in (summary, content) if t)
    return _versioned(
        project,
        instance,
        source_id=str(node["id"]),
        updated_at=str(node.get("updatedAt") or node["createdAt"]),
        author=user(node.get("creator")),
        header=f"Project {project.name}",
        body=body,
        resolve=resolve,
        metadata={
            "kind": "project",
            "url": project.url,
            "thread": f"project:{project.id}",
            "status": project.status,
        },
        extra=(user(node.get("lead")),),
    )


def document_records(
    node: Json, place: Place, instance: str, resolve: Resolve
) -> list[dict[str, Any]]:
    """A document's current version: its title, then its text.

    Its author is who created it; who last edited it, when someone else, is a
    participant.
    """
    title = " ".join(str(node.get("title") or "").split()) or "Untitled"
    return _versioned(
        place,
        instance,
        source_id=str(node["id"]),
        updated_at=str(node.get("updatedAt") or node["createdAt"]),
        author=user(node.get("creator")),
        header=f"Document: {title}",
        body=clean(node.get("content")),
        resolve=resolve,
        metadata={
            "kind": "document",
            "url": str(node.get("url") or ""),
            "title": title,
            **document_thread(node),
        },
        extra=(user(node.get("updatedBy")),),
    )


def account(person: Person) -> dict[str, Any]:
    """What an export keeps about one account, for identity checks."""
    return {
        "id": person.get("id"),
        "name": person["name"],
        "handle": person.get("handle"),
        "email": person.get("email"),
        "bot": bool(person.get("bot")),
    }
