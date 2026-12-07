"""A fake Linear GraphQL API serving fixed data, paging where asked, for the tests."""

import json
from typing import Any, cast, final

import httpx
from honcho_linear.client import LinearClient

KEY = "lin_api_secret_key_value"
ORG = {"id": "org-1", "name": "Acme", "urlKey": "acme"}

ALEX = {
    "id": "u-alex",
    "name": "Alex Doe",
    "displayName": "alex",
    "email": "Alex@Acme.test",
    "app": False,
}
SAM = {
    "id": "u-sam",
    "name": "Sam Roe",
    "displayName": "sam",
    "email": None,
    "app": False,
}
NEWBIE = {
    "id": "u-new",
    # Linear's default for someone who never set a name.
    "name": "nia@acme.test",
    "displayName": "newbie",
    "email": "nia@acme.test",
    "app": False,
}
AGENT = {
    "id": "u-agent",
    "name": "Helper Agent",
    "displayName": "helper",
    "email": "helper@agents.test",
    "app": True,
}
REQUESTER = {
    "id": "x-1",
    "name": "Pat Customer",
    "displayName": "pat",
    "email": "pat@customer.test",
}
SENTRY = {"id": None, "type": "sentry", "subType": None, "name": "Sentry"}
IMPORT = {"id": None, "type": "import", "subType": None, "name": "GitHub import"}
GITHUB = {"id": "gh-1", "type": "integration", "subType": "github", "name": "GitHub"}


def page(nodes: list[Any], cursor: str | None = None) -> dict[str, Any]:
    return {
        "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
        "nodes": nodes,
    }


def team(key: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": f"t-{key.lower()}",
        "key": key,
        "name": f"{key} team",
        "visibility": "public",
        "retiredAt": None,
        "archivedAt": None,
        "organization": {"id": ORG["id"]},
        **extra,
    }


def comment(
    comment_id: str,
    at: str,
    body: str,
    *,
    by: dict[str, Any] | None = None,
    external: dict[str, Any] | None = None,
    bot: dict[str, Any] | None = None,
    parent: str | None = None,
    edited: str | None = None,
) -> dict[str, Any]:
    return {
        "id": comment_id,
        "body": body,
        "url": f"https://linear.app/acme/issue/x#comment-{comment_id}",
        "createdAt": at,
        "editedAt": edited,
        "parent": {"id": parent} if parent else None,
        "user": by,
        "externalUser": external,
        "botActor": bot,
    }


def issue(
    issue_id: str,
    identifier: str,
    at: str,
    updated: str,
    *,
    title: str,
    description: str | None,
    creator: dict[str, Any] | None = ALEX,
    external: dict[str, Any] | None = None,
    bot: dict[str, Any] | None = None,
    assignee: dict[str, Any] | None = None,
    comments: dict[str, Any] | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    return {
        "id": issue_id,
        "identifier": identifier,
        "title": title,
        "description": description,
        "url": f"https://linear.app/acme/issue/{identifier}",
        "createdAt": at,
        "updatedAt": updated,
        "integrationSourceType": source,
        "state": {"name": "In Progress", "type": "started"},
        "project": {"name": "Launch"},
        "parent": None,
        "creator": creator,
        "externalUserCreator": external,
        "botActor": bot,
        "assignee": assignee,
        "comments": comments or page([]),
    }


@final
class FakeLinear:
    """Serves the connector's queries from fixed data, paging where asked."""

    def __init__(self) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self.teams = {
            "ENG": team("ENG"),
            "OPS": team("OPS"),
            "SEC": team("SEC", visibility="private"),
            "OLD": team("OLD", retiredAt="2026-01-01T00:00:00.000Z"),
        }
        self.members = {"t-eng": [ALEX, SAM, NEWBIE]}
        self.users = [ALEX, SAM, NEWBIE, AGENT]
        self.forbidden: set[str] = set()
        self.issues = [
            issue(
                "i-1",
                "ENG-1",
                "2026-10-15T09:00:00.000Z",
                "2026-11-05T00:00:00.000Z",
                title="Crash on  login",
                description="It crashes.\n\n<!-- template -->\nSee [@sam](https://linear.app/acme/profiles/sam).",
                assignee=NEWBIE,
                comments=page(
                    [
                        comment(
                            "c-1", "2026-10-20T10:00:00.000Z", "Same here.", by=SAM
                        ),
                        comment(
                            "c-2",
                            "2026-10-20T11:00:00.000Z",
                            "On it, @newbie and `@alex`.",
                            by=ALEX,
                            parent="c-1",
                            edited="2026-10-20T11:05:00.000Z",
                        ),
                    ],
                    "more",
                ),
            ),
            issue(
                "i-2",
                "ENG-2",
                "2026-11-02T08:00:00+02:00",
                "2026-11-03T00:00:00.000Z",
                title="Error spike",
                description=None,
                creator=None,
                bot=SENTRY,
                comments=page(
                    [
                        comment(
                            "c-4", "2026-11-02T07:00:00.000Z", "Triage: ", by=AGENT
                        ),
                        comment("c-5", "2026-11-02T07:30:00.000Z", "   "),
                    ]
                ),
            ),
            issue(
                "i-3",
                "ENG-3",
                "2026-09-01T00:00:00.000Z",
                "2026-09-02T00:00:00.000Z",
                title="Asked from Slack",
                description="Please export CSV.",
                creator=None,
                external=REQUESTER,
            ),
            issue(
                "i-4",
                "ENG-4",
                "2026-08-01T00:00:00.000Z",
                "2026-08-02T00:00:00.000Z",
                title="From GitHub",
                description="Opened on GitHub.",
                creator=None,
                bot=GITHUB,
                source="github",
                comments=page(
                    [
                        comment(
                            "c-6", "2026-08-01T01:00:00.000Z", "Synced.", bot=GITHUB
                        ),
                        comment("c-7", "2026-08-01T02:00:00.000Z", "Native.", by=SAM),
                        comment(
                            "c-8",
                            "2026-08-01T03:00:00.000Z",
                            "Imported.",
                            bot=IMPORT,
                        ),
                    ]
                ),
            ),
        ]
        self.projects: dict[str, dict[str, Any]] = {
            "p-1": {
                "id": "p-1",
                "name": "Launch",
                "url": "https://linear.app/acme/project/launch",
                "description": "Ship v2.",
                "content": "## Goal\nShip it by @sam's date.",
                "createdAt": "2026-10-01T00:00:00.000Z",
                "updatedAt": "2026-11-10T00:00:00.000Z",
                "status": {"type": "started"},
                "creator": ALEX,
                "lead": SAM,
                "members": page([{"id": "u-alex"}, {"id": "u-sam"}]),
                "teams": ["t-eng", "t-ops"],
            },
            "p-2": {
                "id": "p-2",
                "name": "Old",
                "url": "https://linear.app/acme/project/old",
                "description": "",
                "content": None,
                "createdAt": "2026-01-01T00:00:00.000Z",
                "updatedAt": "2026-06-01T00:00:00.000Z",
                "status": {"type": "completed"},
                "creator": SAM,
                "lead": None,
                "members": page([]),
                "teams": ["t-eng"],
            },
        }
        self.updates: list[dict[str, Any]] = [
            {
                "id": "u-1",
                "body": "Going well.",
                "url": "https://linear.app/acme/update/u-1",
                "health": "onTrack",
                "createdAt": "2026-11-08T00:00:00.000Z",
                "editedAt": None,
                "updatedAt": "2026-11-08T00:00:00.000Z",
                "project": {"id": "p-1"},
                "user": SAM,
                "comments": page(
                    [comment("uc-1", "2026-11-08T01:00:00.000Z", "Nice.", by=ALEX)]
                ),
            }
        ]
        long_section = "word " * 3_000
        self.documents: list[dict[str, Any]] = [
            {
                "id": "d-1",
                "title": "Design",
                "content": "".join(
                    f"# Part {n}\n{long_section}\n\n" for n in range(1, 4)
                ).strip(),
                "url": "https://linear.app/acme/document/design",
                "createdAt": "2026-10-02T00:00:00.000Z",
                "updatedAt": "2026-11-09T00:00:00.000Z",
                "trashed": False,
                "personalUser": None,
                "project": {"id": "p-1"},
                "creator": ALEX,
                "updatedBy": NEWBIE,
                "comments": page(
                    [comment("dc-1", "2026-11-09T12:00:00.000Z", "LGTM", by=SAM)]
                ),
            },
            {
                "id": "d-2",
                "title": "My notes",
                "content": "private",
                "url": "",
                "createdAt": "2026-10-02T00:00:00.000Z",
                "updatedAt": "2026-11-09T00:00:00.000Z",
                "trashed": False,
                "personalUser": {"id": "u-alex"},
                "project": {"id": "p-1"},
                "creator": ALEX,
                "updatedBy": ALEX,
                "comments": page([]),
            },
            {
                "id": "d-3",
                "title": "Trash",
                "content": "gone",
                "url": "",
                "createdAt": "2026-10-02T00:00:00.000Z",
                "updatedAt": "2026-11-09T00:00:00.000Z",
                "trashed": True,
                "personalUser": None,
                "project": {"id": "p-1"},
                "creator": ALEX,
                "updatedBy": ALEX,
                "comments": page([]),
            },
        ]
        # A project's members past the first page, read on their own.
        self.more_members: dict[str, list[dict[str, Any]]] = {}
        # Comments by when they last changed, with what they're on: for `since`.
        self.changed_comments: list[dict[str, Any]] = []
        self.comments_rest = {
            "i-1": [
                comment("c-1", "2026-10-20T10:00:00.000Z", "Same here.", by=SAM),
                comment(
                    "c-2",
                    "2026-10-20T11:00:00.000Z",
                    "On it, @newbie and `@alex`.",
                    by=ALEX,
                    parent="c-1",
                    edited="2026-10-20T11:05:00.000Z",
                ),
                comment(
                    "c-3",
                    "2026-11-01T10:00:00.000Z",
                    "Synced from Slack.",
                    external=REQUESTER,
                ),
            ]
        }

    def _issue_matches(self, node: dict[str, Any], where: dict[str, Any]) -> bool:
        if not where:
            return True
        ors = cast(list[dict[str, Any]], where["or"])
        since = cast(str, ors[0]["updatedAt"]["gte"])
        comments = [
            *node["comments"]["nodes"],
            *self.comments_rest.get(node["id"], []),
        ]
        return node["updatedAt"] >= since or any(
            (c["editedAt"] or c["createdAt"]) >= since for c in comments
        )

    @staticmethod
    def _matches(node: dict[str, Any], where: dict[str, Any]) -> bool:
        """The filters the connector sends for projects, updates and documents."""
        for key, value in where.items():
            if key == "project":
                project = cast(dict[str, Any], node["project"])
                if project["id"] not in value["id"]["in"]:
                    return False
            elif key == "id":
                if node["id"] not in value["in"]:
                    return False
            elif key == "updatedAt":
                if node["updatedAt"] < value["gte"]:
                    return False
            elif key == "personalUser":
                if node.get("personalUser") is not None:
                    return False
            elif key == "or":
                if not any(
                    FakeLinear._matches(node, cast(dict[str, Any], w))
                    for w in cast(list[Any], value)
                ):
                    return False
            else:
                raise AssertionError(f"unexpected filter {key}")
        return True

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == KEY
        body = json.loads(request.content)
        query: str = body["query"]
        variables: dict[str, Any] = body["variables"]
        self.queries.append((query, variables))
        where = cast(dict[str, Any], variables.get("filter") or {})
        if "teams(first:" in query:
            wanted = cast(dict[str, Any], where.get("key") or {}).get("eq")
            found = [
                t for t in self.teams.values() if wanted is None or t["key"] == wanted
            ]
            return httpx.Response(200, json={"data": {"teams": page(found)}})
        if "projects(first: 50" in query:
            listed = [
                {
                    k: p[k]
                    for k in ("id", "name", "url", "updatedAt", "status", "members")
                }
                for p in self.projects.values()
                if variables["team"] in p["teams"]
            ]
            return httpx.Response(
                200, json={"data": {"team": {"projects": page(listed)}}}
            )
        if "projects(first:" in query:
            found = [
                {k: v for k, v in p.items() if k not in ("teams", "members")}
                for p in self.projects.values()
                if self._matches(p, where)
            ]
            return httpx.Response(200, json={"data": {"projects": page(found)}})
        if "projectUpdates(first:" in query:
            found = [u for u in self.updates if self._matches(u, where)]
            return httpx.Response(200, json={"data": {"projectUpdates": page(found)}})
        if "documents(first:" in query:
            found = [d for d in self.documents if self._matches(d, where)]
            return httpx.Response(200, json={"data": {"documents": page(found)}})
        if "comments(first: 100, after: $after, filter:" in query:
            since = cast(str, where["updatedAt"]["gte"])
            found = [c for c in self.changed_comments if c["updatedAt"] >= since]
            return httpx.Response(200, json={"data": {"comments": page(found)}})
        if "project(id:" in query:
            rest = self.more_members.get(variables["id"], [])
            return httpx.Response(
                200, json={"data": {"project": {"members": page(rest)}}}
            )
        if "organization {" in query:
            return httpx.Response(200, json={"data": {"organization": ORG}})
        if "users(first:" in query:
            return httpx.Response(200, json={"data": {"users": page(self.users)}})
        if "members(first:" in query:
            people = self.members.get(variables["team"], [])
            return httpx.Response(
                200,
                json={
                    "data": {
                        "team": {"members": page([{"id": p["id"]} for p in people])}
                    }
                },
            )
        if "issues(first:" in query:
            if variables["team"] in self.forbidden:
                return httpx.Response(
                    400,
                    json={
                        "data": None,
                        "errors": [
                            {
                                "message": "secret text",
                                "extensions": {"code": "FORBIDDEN"},
                                "path": ["team"],
                            }
                        ],
                    },
                )
            found = self.issues if variables["team"] == "t-eng" else []
            found = [i for i in found if self._issue_matches(i, where)]
            # Two pages, to exercise paging.
            if variables.get("after") is None and len(found) > 1:
                return httpx.Response(
                    200,
                    json={"data": {"team": {"issues": page(found[:1], "p2")}}},
                )
            rest = found[1:] if variables.get("after") == "p2" else found
            return httpx.Response(200, json={"data": {"team": {"issues": page(rest)}}})
        if "issue(id:" in query:
            found = self.comments_rest[variables["id"]]
            return httpx.Response(
                200, json={"data": {"issue": {"comments": page(found)}}}
            )
        raise AssertionError(f"unexpected query: {query}")


def client_for(fake: FakeLinear, slept: list[float] | None = None) -> LinearClient:
    return LinearClient(
        KEY,
        transport=httpx.MockTransport(fake.handle),
        sleep=(slept.append if slept is not None else lambda _s: None),
        now=lambda: 1_000.0,
    )
