"""Walk Linear teams and hand each one's records, oldest first, to a sink.

A team is read whole before any of it is sent: its issues (archived ones too)
with every comment, and its projects, each with its updates and documents and
their comments. The team's issues are one session; each project is its own.
Records are sorted by time and sent in order, since the ingest API keeps
arrival order within a session. A team that can't be read completely sends
nothing.
"""

import contextlib
import datetime
import json
import logging
import os
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, final

from honcho import BotRecords, filter_bot_records

from honcho_linear.client import LinearClient, LinearError
from honcho_linear.mapping import (
    Issue,
    Json,
    Person,
    Place,
    Project,
    Team,
    account,
    comment_record,
    document_records,
    document_thread,
    issue_record,
    nodes,
    obj,
    project_records,
    project_update_record,
    synced_from_github,
    update_thread,
    user,
)

logger = logging.getLogger(__name__)

_PAGE = "pageInfo { hasNextPage endCursor }"
_USER = "id name displayName email app"
_EXTERNAL = "id name displayName email"
_BOT = "id type subType name"
_COMMENT = (
    "id body url createdAt editedAt parent { id }"
    + f" user {{ {_USER} }} externalUser {{ {_EXTERNAL} }} botActor {{ {_BOT} }}"
)
_TEAM = "id key name visibility retiredAt archivedAt organization { id }"
# Page sizes keep a query under Linear's complexity limit per request: items
# with their first comments, then any further comments a page at a time.
_PER_PAGE = 25
_FIRST_COMMENTS = 20
# Project IDs per filter, when updates and documents are read for several
# projects at once.
_ID_BATCH = 100

ORGANIZATION_QUERY = "query { organization { id name urlKey } }"

TEAMS_QUERY = f"""
query($after: String, $filter: TeamFilter) {{
  teams(first: 100, after: $after, filter: $filter) {{ {_PAGE} nodes {{ {_TEAM} }} }}
}}"""

MEMBERS_QUERY = f"""
query($team: String!, $after: String) {{
  team(id: $team) {{
    members(first: 100, after: $after, includeDisabled: true) {{ {_PAGE} nodes {{ id }} }}
  }}
}}"""

USERS_QUERY = f"""
query($after: String) {{
  users(first: 100, after: $after, includeDisabled: true) {{ {_PAGE} nodes {{ {_USER} }} }}
}}"""

_FIRST_COMMENTS_FIELD = (
    f"comments(first: {_FIRST_COMMENTS}, includeArchived: true)"
    + f" {{ {_PAGE} nodes {{ {_COMMENT} }} }}"
)

ISSUES_QUERY = f"""
query($team: String!, $after: String, $filter: IssueFilter) {{
  team(id: $team) {{
    issues(first: {_PER_PAGE}, after: $after, filter: $filter,
           includeArchived: true, orderBy: updatedAt) {{
      {_PAGE}
      nodes {{
        id identifier title description url createdAt updatedAt integrationSourceType
        state {{ name type }} project {{ name }} parent {{ identifier }}
        creator {{ {_USER} }} externalUserCreator {{ {_EXTERNAL} }}
        botActor {{ {_BOT} }} assignee {{ {_USER} }}
        {_FIRST_COMMENTS_FIELD}
      }}
    }}
  }}
}}"""

# A team's projects, without their text: what a project's session needs.
PROJECT_LIST_QUERY = f"""
query($team: String!, $after: String) {{
  team(id: $team) {{
    projects(first: 50, after: $after, includeArchived: true) {{
      {_PAGE}
      nodes {{
        id name url updatedAt status {{ type }}
        members(first: 100, includeDisabled: true) {{ {_PAGE} nodes {{ id }} }}
      }}
    }}
  }}
}}"""

PROJECT_MEMBERS_QUERY = f"""
query($id: String!, $after: String) {{
  project(id: $id) {{
    members(first: 100, after: $after, includeDisabled: true) {{ {_PAGE} nodes {{ id }} }}
  }}
}}"""

# The text of projects that changed.
PROJECTS_QUERY = f"""
query($after: String, $filter: ProjectFilter) {{
  projects(first: {_PER_PAGE}, after: $after, filter: $filter, includeArchived: true) {{
    {_PAGE}
    nodes {{
      id name url description content createdAt updatedAt status {{ type }}
      creator {{ {_USER} }} lead {{ {_USER} }}
    }}
  }}
}}"""

UPDATES_QUERY = f"""
query($after: String, $filter: ProjectUpdateFilter) {{
  projectUpdates(first: {_PER_PAGE}, after: $after, filter: $filter, includeArchived: true) {{
    {_PAGE}
    nodes {{
      id body url health createdAt editedAt project {{ id }} user {{ {_USER} }}
      {_FIRST_COMMENTS_FIELD}
    }}
  }}
}}"""

DOCUMENTS_QUERY = f"""
query($after: String, $filter: DocumentFilter) {{
  documents(first: {_PER_PAGE}, after: $after, filter: $filter, includeArchived: true) {{
    {_PAGE}
    nodes {{
      id title content url createdAt updatedAt trashed project {{ id }}
      creator {{ {_USER} }} updatedBy {{ {_USER} }}
      {_FIRST_COMMENTS_FIELD}
    }}
  }}
}}"""

CHANGED_COMMENTS_QUERY = f"""
query($after: String, $filter: CommentFilter) {{
  comments(first: 100, after: $after, filter: $filter, includeArchived: true) {{
    {_PAGE}
    nodes {{ id projectUpdate {{ id }} documentContent {{ document {{ id }} }} }}
  }}
}}"""


def _more_comments_query(kind: str) -> str:
    return f"""
query($id: String!, $after: String) {{
  {kind}(id: $id) {{
    comments(first: 100, after: $after, includeArchived: true) {{
      {_PAGE} nodes {{ {_COMMENT} }}
    }}
  }}
}}"""


class Sink(Protocol):
    """Where exported records go."""

    def container(self, place: Place, members: Sequence[str]) -> None:
        """A team's or a project's records follow; `members` are its members'
        user IDs."""
        ...

    def record(self, record: dict[str, Any]) -> None: ...

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        """The export finished: flush, and keep the accounts and summary."""
        ...


class SelectionError(ValueError):
    """The requested teams can't be exported as asked."""


def _paged(
    client: LinearClient,
    query: str,
    variables: dict[str, Any],
    pick: Callable[[dict[str, Any]], Json],
) -> list[Json]:
    """Every node of a connection, page by page."""
    found: list[Json] = []
    after: str | None = None
    while True:
        conn = pick(client.query(query, {**variables, "after": after}))
        found.extend(nodes(conn))
        page = obj(conn.get("pageInfo"))
        if not page.get("hasNextPage"):
            return found
        after = str(page["endCursor"])


def organization(client: LinearClient) -> Json:
    """The workspace the key belongs to: its ID, name and URL key."""
    found = obj(client.query(ORGANIZATION_QUERY).get("organization"))
    if not found.get("id"):
        raise SelectionError("This key can't read its Linear workspace")
    return found


def select(client: LinearClient, keys: Sequence[str], all_teams: bool) -> list[Team]:
    """The teams to export: each named one, and with `all_teams` every public one.

    `all_teams` skips private and restricted teams and retired or archived
    ones; a private team is read only when it's named.

    Raises:
        SelectionError: nothing was asked for, or a named team doesn't exist or
            can't be read with this key.
    """
    if not keys and not all_teams:
        raise SelectionError("Name a team (--team KEY) or pass --all-teams")
    chosen: dict[str, Team] = {}
    for key in keys:
        found = _paged(
            client,
            TEAMS_QUERY,
            {"filter": {"key": {"eq": key.strip()}}},
            lambda d: obj(d.get("teams")),
        )
        if not found:
            raise SelectionError(f"No team {key} that this key can read")
        team = Team.from_node(found[0])
        chosen.setdefault(team.id, team)
    if all_teams:
        for node in _paged(client, TEAMS_QUERY, {}, lambda d: obj(d.get("teams"))):
            team = Team.from_node(node)
            if team.visibility != "public":
                continue
            if node.get("retiredAt") or node.get("archivedAt"):
                continue
            chosen.setdefault(team.id, team)
    return sorted(chosen.values(), key=lambda team: team.key)


def members(client: LinearClient, team: Team) -> list[str]:
    """The user IDs of a team's members, disabled ones too."""
    found = _paged(
        client,
        MEMBERS_QUERY,
        {"team": team.id},
        lambda d: obj(obj(d.get("team")).get("members")),
    )
    return sorted(str(n["id"]) for n in found if n.get("id"))


def users(client: LinearClient) -> list[Json]:
    """Every user in the workspace, disabled ones too: who mentions can name."""
    return _paged(client, USERS_QUERY, {}, lambda d: obj(d.get("users")))


@dataclass
class ProjectFetched:
    """A project, with what changed in it: updates and documents, each with
    every comment."""

    node: Json
    project: Project
    members: list[str]
    changed: bool
    """Whether the project itself (its name, summary or description) is to be sent."""
    updates: list[tuple[Json, list[Json]]] = field(default_factory=list)
    documents: list[tuple[Json, list[Json]]] = field(default_factory=list)


@dataclass
class Fetched:
    """What one team holds, read in full: each issue with its comments, and its
    projects."""

    issues: list[tuple[Json, list[Json]]]
    projects: list[ProjectFetched] = field(default_factory=list)


def _comments(client: LinearClient, kind: str, node: Json) -> list[Json]:
    """Every comment on an issue, update or document: the first page read with
    it, or, when there are more, all of them again a hundred to a page."""
    first = obj(node.get("comments"))
    if not obj(first.get("pageInfo")).get("hasNextPage"):
        return nodes(first)
    return _paged(
        client,
        _more_comments_query(kind),
        {"id": str(node["id"])},
        lambda d: obj(obj(d.get(kind)).get("comments")),
    )


def _batches(ids: Sequence[str]) -> list[list[str]]:
    return [list(ids[i : i + _ID_BATCH]) for i in range(0, len(ids), _ID_BATCH)]


def _changed_by_comment(
    client: LinearClient, project_ids: Sequence[str], since: str
) -> tuple[set[str], set[str]]:
    """Updates and documents in these projects with a comment changed since."""
    updates: set[str] = set()
    documents: set[str] = set()
    for batch in _batches(project_ids):
        in_projects = {"project": {"id": {"in": batch}}}
        found = _paged(
            client,
            CHANGED_COMMENTS_QUERY,
            {
                "filter": {
                    "updatedAt": {"gte": since},
                    "or": [
                        {"projectUpdate": in_projects},
                        {"documentContent": {"document": in_projects}},
                    ],
                }
            },
            lambda d: obj(d.get("comments")),
        )
        for comment in found:
            update_id = obj(comment.get("projectUpdate")).get("id")
            if update_id:
                updates.add(str(update_id))
            document_id = obj(obj(comment.get("documentContent")).get("document")).get(
                "id"
            )
            if document_id:
                documents.add(str(document_id))
    return updates, documents


def _changed(
    client: LinearClient,
    query: str,
    root: str,
    project_ids: Sequence[str],
    since: str | None,
    also: set[str],
    extra: dict[str, Any] | None = None,
) -> list[Json]:
    """Updates or documents in these projects: all of them, or those changed
    since `since` and those named in `also` (their comments changed)."""
    found: list[Json] = []
    for batch in _batches(project_ids):
        where: dict[str, Any] = {"project": {"id": {"in": batch}}, **(extra or {})}
        if since is not None:
            changed: list[dict[str, Any]] = [{"updatedAt": {"gte": since}}]
            if also:
                changed.append({"id": {"in": sorted(also)}})
            where["or"] = changed
        found.extend(
            _paged(client, query, {"filter": where}, lambda d: obj(d.get(root)))
        )
    return found


def _project_members(client: LinearClient, node: Json) -> list[str]:
    """A project's members' user IDs: the first page read with it, or, when
    there are more, all of them."""
    first = obj(node.get("members"))
    found = nodes(first)
    if obj(first.get("pageInfo")).get("hasNextPage"):
        found = _paged(
            client,
            PROJECT_MEMBERS_QUERY,
            {"id": str(node["id"])},
            lambda d: obj(obj(d.get("project")).get("members")),
        )
    return sorted(str(m["id"]) for m in found if m.get("id"))


def fetch_projects(
    client: LinearClient,
    team: Team,
    since: str | None,
    seen: set[str],
    organization_id: str,
    project_since: Mapping[str, str | None] | None = None,
    project_default: str | None = None,
) -> list[ProjectFetched]:
    """A team's projects not read already (`seen`, which this adds to), each
    with its updates and documents: all of them, or what changed since `since`.

    With `project_since` (following), each project is read from its own time
    there instead, and one not in it from `project_default`: never from the
    team's time, which can pass a project's record that wasn't settled.

    A project's own text is sent when it changed since then. A document only
    one person can see (Linear's private documents) is never read.
    """
    listed = [
        node
        for node in _paged(
            client,
            PROJECT_LIST_QUERY,
            {"team": team.id},
            lambda d: obj(obj(d.get("team")).get("projects")),
        )
        if str(node["id"]) not in seen
    ]
    ids = sorted(str(node["id"]) for node in listed)
    seen.update(ids)
    if not ids:
        return []
    projects: dict[str, ProjectFetched] = {
        str(node["id"]): ProjectFetched(
            node=node,
            project=Project.from_node(node, organization_id),
            members=_project_members(client, node),
            changed=False,
        )
        for node in listed
    }
    # Projects read since the same time are read together.
    by_since: dict[str | None, list[str]] = {}
    for project_id in ids:
        own = (
            project_since.get(project_id, project_default)
            if project_since is not None
            else since
        )
        by_since.setdefault(own, []).append(project_id)
    for group_since, group in by_since.items():
        _fill_projects(client, projects, group, group_since)
    return [projects[i] for i in ids]


def _fill_projects(
    client: LinearClient,
    projects: dict[str, ProjectFetched],
    ids: list[str],
    since: str | None,
) -> None:
    """Read these projects' text if it changed since `since`, and their
    updates and documents changed or commented on since."""
    changed = [
        i
        for i in ids
        if since is None or str(projects[i].node.get("updatedAt") or "") >= since
    ]
    for batch in _batches(changed):
        for node in _paged(
            client,
            PROJECTS_QUERY,
            {"filter": {"id": {"in": batch}}},
            lambda d: obj(d.get("projects")),
        ):
            owner = projects.get(str(node["id"]))
            if owner is not None:
                owner.node = node
                owner.changed = True
    commented_updates: set[str] = set()
    commented_documents: set[str] = set()
    if since is not None:
        commented_updates, commented_documents = _changed_by_comment(client, ids, since)
    for node in _changed(
        client, UPDATES_QUERY, "projectUpdates", ids, since, commented_updates
    ):
        owner = projects.get(str(obj(node.get("project")).get("id")))
        if owner is not None:
            owner.updates.append((node, _comments(client, "projectUpdate", node)))
    for node in _changed(
        client,
        DOCUMENTS_QUERY,
        "documents",
        ids,
        since,
        commented_documents,
        extra={"personalUser": {"null": True}},
    ):
        owner = projects.get(str(obj(node.get("project")).get("id")))
        if owner is not None and not node.get("trashed"):
            owner.documents.append((node, _comments(client, "document", node)))


def fetch(
    client: LinearClient,
    team: Team,
    since: str | None,
    *,
    projects_seen: set[str] | None = None,
    organization_id: str = "",
    project_since: Mapping[str, str | None] | None = None,
    project_default: str | None = None,
) -> Fetched:
    """Read a team's issues, archived ones too, with every comment, and (with
    `projects_seen`) its projects not read already.

    `since` keeps the issues updated since then, or with a comment changed
    since then, each one whole; for projects, see `fetch_projects`.
    """
    variables: dict[str, Any] = {"team": team.id}
    if since is not None:
        variables["filter"] = {
            "or": [
                {"updatedAt": {"gte": since}},
                {"comments": {"some": {"updatedAt": {"gte": since}}}},
            ]
        }
    found = _paged(
        client,
        ISSUES_QUERY,
        variables,
        lambda d: obj(obj(d.get("team")).get("issues")),
    )
    issues = [(node, _comments(client, "issue", node)) for node in found]
    projects = (
        fetch_projects(
            client,
            team,
            since,
            projects_seen,
            organization_id,
            project_since,
            project_default,
        )
        if projects_seen is not None
        else []
    )
    return Fetched(issues=issues, projects=projects)


def directory(people: Iterable[Json]) -> dict[str, Person]:
    """Users by the names a mention can use: display name, then full name."""
    by_name: dict[str, Person] = {}
    found = [p for p in (user(node) for node in people) if p is not None]
    for p in found:
        if p.get("handle"):
            by_name.setdefault(str(p["handle"]).casefold(), p)
    for p in found:
        by_name.setdefault(str(p["name"]).casefold(), p)
    return by_name


def _comment_records(
    comments: list[Json],
    about: str,
    thread: dict[str, Any],
    place: Place,
    instance: str,
    resolve: Callable[[str], Person | None],
    skipped: Counter[str],
    keep_github_synced: bool,
    *,
    about_revised_at: str | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    by_id = {str(c["id"]): c for c in comments}
    for comment in comments:
        if not keep_github_synced and synced_from_github(comment):
            skipped["synced_from_github"] += 1
            continue
        replied = by_id.get(str(obj(comment.get("parent")).get("id")))
        record = comment_record(
            comment,
            about,
            thread,
            place,
            instance,
            resolve,
            replied,
            about_revised_at=about_revised_at,
        )
        if record is None:
            skipped["empty"] += 1
        else:
            records.append(record)
    return records


def _note_accounts(
    records: list[dict[str, Any]], accounts: dict[str, dict[str, Any]]
) -> None:
    for record in records:
        for p in [record["author"], *record["participants"]]:
            if p:
                accounts.setdefault(str(p.get("id") or p["name"]), account(p))


def records_for(
    team: Team,
    fetched: Fetched,
    instance: str,
    people: dict[str, Person],
    accounts: dict[str, dict[str, Any]],
    *,
    keep_github_synced: bool = False,
) -> tuple[list[tuple[Place, list[str], list[dict[str, Any]]]], Counter[str]]:
    """A team's records, then each project's, each oldest first, and what was
    skipped.

    Returns one entry per session: the team or project, its members' user IDs,
    and its records. A project with nothing to send has no entry.

    What Linear brought in from GitHub (issues created from GitHub issues,
    comments synced from them, a GitHub import) is skipped unless
    `keep_github_synced`: the GitHub connector reads the originals, with their
    real authors. Comments written in Linear on such an issue are kept.

    Adds every author and participant to `accounts`.
    """

    def resolve(name: str) -> Person | None:
        return people.get(name.casefold())

    skipped: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    for node, comments in fetched.issues:
        issue = Issue.from_node(node)
        if keep_github_synced or not synced_from_github(node):
            records.append(issue_record(node, issue, team, instance, resolve))
        else:
            skipped["synced_from_github"] += 1
        records += _comment_records(
            comments,
            issue.identifier,
            issue.metadata(),
            team,
            instance,
            resolve,
            skipped,
            keep_github_synced,
            about_revised_at=node.get("updatedAt"),
        )
    records.sort(key=lambda r: (r["created_at"], r["source_id"]))
    sessions: list[tuple[Place, list[str], list[dict[str, Any]]]] = [
        (team, [], records)
    ]

    for fetched_project in fetched.projects:
        project = fetched_project.project
        found: list[dict[str, Any]] = []
        if fetched_project.changed:
            found += project_records(fetched_project.node, project, instance, resolve)
        for node, comments in fetched_project.updates:
            update = project_update_record(node, project, instance, resolve)
            if update is None:
                skipped["empty"] += 1
            else:
                found.append(update)
            found += _comment_records(
                comments,
                "a project update",
                update_thread(node),
                project,
                instance,
                resolve,
                skipped,
                keep_github_synced,
            )
        for node, comments in fetched_project.documents:
            found += document_records(node, project, instance, resolve)
            found += _comment_records(
                comments,
                "a document",
                document_thread(node),
                project,
                instance,
                resolve,
                skipped,
                keep_github_synced,
            )
        if found:
            found.sort(key=lambda r: (r["created_at"], r["source_id"]))
            sessions.append((project, fetched_project.members, found))

    for _, _, session_records in sessions:
        _note_accounts(session_records, accounts)
    return sessions, skipped


@dataclass
class Stats:
    records: int = 0
    teams: int = 0
    projects: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    unreadable: dict[str, str] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not self.unreadable


def export(
    client: LinearClient,
    keys: Sequence[str],
    all_teams: bool,
    make_sink: Callable[[], Sink],
    *,
    since: str | None = None,
    keep_github_synced: bool = False,
    projects: bool = True,
    progress: Callable[[str], None] = logger.info,
) -> tuple[Stats, Sink]:
    """Read the selected teams into a sink: each team's issues, then (unless not
    wanted) its projects, each session oldest first.

    The sink is made only once the selection is known to be valid, so a bad
    selection never creates a workspace or an output file. `since` (ISO 8601)
    keeps what changed since then, each issue, update and document whole.
    `keep_github_synced`: see `records_for`. A project shared by several teams
    is read with the first of them.
    """
    org = organization(client)
    selected = select(client, keys, all_teams)
    people = directory(users(client))
    sink = make_sink()
    instance = str(org["id"])
    stats = Stats()
    accounts: dict[str, dict[str, Any]] = {}
    projects_seen: set[str] | None = set() if projects else None
    for team in selected:
        before = set(projects_seen) if projects_seen is not None else None
        try:
            team_members = members(client, team)
            fetched = fetch(
                client,
                team,
                since,
                projects_seen=projects_seen,
                organization_id=instance,
            )
            sessions, skipped = records_for(
                team,
                fetched,
                instance,
                people,
                accounts,
                keep_github_synced=keep_github_synced,
            )
        except LinearError as error:
            logger.warning("Couldn't read %s: %s", team.key, error)
            stats.unreadable[team.key] = str(error)
            if before is not None and projects_seen is not None:
                # Its projects can still be read with another team.
                projects_seen.intersection_update(before)
            continue
        count = 0
        for place, place_members, records in sessions:
            sink.container(place, team_members if place is team else place_members)
            for record in records:
                sink.record(record)
            count += len(records)
        stats.teams += 1
        stats.projects += len(sessions) - 1
        stats.records += count
        stats.skipped.update(skipped)
        progress(f"{team.key}: {count} records, {len(sessions) - 1} projects")

    summary = {
        "source": "linear",
        "source_instance": instance,
        "workspace": org.get("urlKey"),
        "exported_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "since": since,
        "records": stats.records,
        "teams": [team.key for team in selected],
        "projects": stats.projects,
        "skipped": dict(stats.skipped),
        "unreadable_teams": stats.unreadable,
        "complete": stats.complete,
        "requests": client.requests,
    }
    sink.close(accounts.values(), summary)
    return stats, sink


def inside_git_worktree(path: Path) -> bool:
    """Whether `path` is inside a git checkout, where exported data could get committed."""
    for parent in [path.resolve(), *path.resolve().parents]:
        if (parent / ".git").exists():
            return True
    return False


@final
class JsonlSink:
    """Writes `records.jsonl`, `accounts.jsonl`, `containers.jsonl` and `export.json`.

    `containers.jsonl` lists each team and project with its members' user IDs:
    who is on which team and project, as Linear declares it.

    Refuses a directory inside a git checkout unless `allow_git_dir`, so exported
    text doesn't end up committed. The directory is opened once, refusing a
    symlink, and every file is created inside that open directory without
    following symlinks, owner-only, so nothing redirects the writes afterwards.
    """

    def __init__(self, directory: Path, *, allow_git_dir: bool = False):
        if inside_git_worktree(directory) and not allow_git_dir:
            raise SelectionError(
                f"{directory} is inside a git checkout, where exported text"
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
        # The new file is created exclusively, so nothing can be swapped in
        # between.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name, dir_fd=self._dir)
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=self._dir,
        )
        return os.fdopen(fd, "w", encoding="utf-8")

    def container(self, place: Place, members: Sequence[str]) -> None:
        kind = "team" if isinstance(place, Team) else "project"
        extra: dict[str, Any] = (
            {"key": place.key, "visibility": place.visibility}
            if isinstance(place, Team)
            else {"url": place.url, "status": place.status}
        )
        self._containers.write(
            json.dumps(
                {
                    **place.as_container(),
                    "kind": kind,
                    **extra,
                    "members": list(members),
                }
            )
            + "\n"
        )

    def record(self, record: dict[str, Any]) -> None:
        self._records.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        self._records.close()
        self._containers.close()
        with self._create("accounts.jsonl") as f:
            for item in sorted(accounts, key=lambda a: (str(a["id"]), a["name"])):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with self._create("export.json") as f:
            f.write(json.dumps(summary, indent=2) + "\n")
        os.close(self._dir)


class IngestError(Exception):
    """The ingest API refused records."""


class _Ingester(Protocol):
    def ingest(self, records: Iterable[Any], *, derive: Any = ...) -> Any: ...


@final
class IngestSink:
    """Sends records through the Python SDK's `ingest()`, deriving later.

    The workspace is created as an auto workspace if it doesn't exist; ingest
    writes only to auto workspaces. Records are sent with `derive: "later"`,
    a team at a time, so nothing is derived until someone calls
    `POST /ingest/derive` (or `honcho ingest derive`).

    `bots` picks the bot records sent (the SDK's `filter_bot_records`): by
    default only those a person interacted with. A team is filtered as a whole,
    since a reply can come after what it answers.
    """

    def __init__(
        self,
        base_url: str,
        workspace: str,
        *,
        api_key: str | None = None,
        client: _Ingester | None = None,
        bots: BotRecords = "interacted",
    ):
        if client is None:
            from honcho import Honcho

            client = Honcho(
                base_url=base_url, api_key=api_key, workspace_id=workspace, auto=True
            )
        self._client: _Ingester = client
        self.workspace: str = workspace
        self.outcomes: Counter[str] = Counter()
        self.rejections: Counter[str] = Counter()
        self.held_back: int = 0
        self._bots: BotRecords = bots
        self._batch: list[dict[str, Any]] = []

    def container(self, place: Place, members: Sequence[str]) -> None:
        del place, members
        self._flush()

    def record(self, record: dict[str, Any]) -> None:
        self._batch.append(record)

    def _flush(self) -> None:
        if not self._batch:
            return
        from honcho import HonchoError

        pending, self._batch = self._batch, []
        try:
            batch, held_back = filter_bot_records(pending, keep=self._bots)
            self.held_back += held_back
            if not batch:
                return
            response = self._client.ingest(batch, derive="later")
        except HonchoError as error:
            # Only the status: the SDK's message can quote the records it sent.
            raise IngestError(
                f"Ingest refused a batch: {type(error).__name__} {error.status or ''}".rstrip()
            ) from None
        except ValueError as error:
            # The filter and the SDK validate records; their messages quote them.
            raise IngestError(
                f"A record didn't validate: {type(error).__name__}"
            ) from None
        for result in response.records:
            self.outcomes[str(result.outcome)] += 1
            if result.reason:
                self.rejections[str(result.reason)] += 1

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        # The server keeps what ingest built; accounts and the summary are for
        # file exports.
        del accounts, summary
        self._flush()
