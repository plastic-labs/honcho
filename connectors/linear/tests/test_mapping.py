"""Linear objects to ingest records, without a server."""

from typing import Any

from honcho_linear.mapping import (
    MAX_CONTENT,
    Issue,
    Team,
    bot_actor,
    clean,
    comment_record,
    external_user,
    issue_record,
    mentions,
    user,
    utc,
)

TEAM = Team(id="t-1", key="ENG", name="Engineering", organization_id="org-1")


def _issue(**extra: Any) -> dict[str, Any]:
    return {
        "id": "i-1",
        "identifier": "ENG-7",
        "title": "Title",
        "description": "Body",
        "url": "https://linear.app/acme/issue/ENG-7",
        "createdAt": "2026-11-01T10:00:00.000Z",
        "updatedAt": "2026-11-02T10:00:00.000Z",
        "state": {"name": "Todo", "type": "unstarted"},
        "project": None,
        "parent": {"identifier": "ENG-1"},
        "creator": {
            "id": "u-1",
            "name": "Alex Doe",
            "displayName": "alex",
            "email": None,
        },
        **extra,
    }


def _nobody(_name: str) -> None:
    return None


def test_mentions_read_profile_links_and_bare_names_outside_code() -> None:
    text = (
        "Ask [@sam](https://linear.app/acme/profiles/sam) or @nia.bee, "
        + "not `@code` nor\n```\n@fenced\n```\nnor me@mail.test. Again @Sam."
    )
    assert mentions(text) == ["sam", "nia.bee"]


def test_clean_drops_comments_nuls_and_blank_runs() -> None:
    assert clean("a\x00b\r\n\n\n\n<!-- hidden -->c") == "ab\n\nc"
    assert clean(None) == ""


def test_utc_is_one_zone_and_millisecond_precision() -> None:
    assert utc("2026-11-02T08:00:00+02:00") == "2026-11-02T06:00:00.000Z"
    assert utc("2026-11-02T08:00:00.123456Z") == "2026-11-02T08:00:00.123Z"


def test_authors() -> None:
    assert user({"id": "u", "name": "A", "displayName": "A", "app": True}) == {
        "id": "u",
        "name": "A",
        "handle": "A",
        "bot": True,
    }
    assert user({"id": None, "name": "A"}) is None
    assert external_user({"id": "x", "name": "Pat", "email": "P@x.test"}) == {
        "id": "external:x",
        "name": "Pat",
        "email": "p@x.test",
    }
    assert bot_actor({"type": "github", "id": "b1", "name": None}) == {
        "id": "bot:github:b1",
        "name": "github",
        "bot": True,
    }
    assert bot_actor({"type": None}) is None


def test_an_issue_record() -> None:
    node = _issue()
    record = issue_record(node, Issue.from_node(node), TEAM, "org-1", _nobody)
    assert record["content"] == "Opened ENG-7: Title\nBody"
    assert record["metadata"]["parent_issue"] == "ENG-1"
    assert "project" not in record["metadata"]
    assert record["container"] == {
        "id": "t-1",
        "name": "Engineering",
        "parent_id": "org-1",
    }
    assert record["participants"] == []


def test_a_long_issue_is_cut_at_the_ingest_limit() -> None:
    node = _issue(description="x" * (MAX_CONTENT + 10))
    record = issue_record(node, Issue.from_node(node), TEAM, "org-1", _nobody)
    assert len(record["content"]) == MAX_CONTENT
    assert record["metadata"]["truncated"] is True


def test_the_author_is_never_a_participant() -> None:
    node = _issue(
        description="cc @alex",
        assignee={"id": "u-1", "name": "Alex Doe", "displayName": "alex"},
    )
    alex = user(node["creator"])

    def resolve(name: str) -> dict[str, Any] | None:
        return alex if name == "alex" else None

    record = issue_record(node, Issue.from_node(node), TEAM, "org-1", resolve)
    assert record["participants"] == []


def test_an_empty_comment_is_no_record() -> None:
    comment = {
        "id": "c",
        "body": "  <!-- x -->  ",
        "createdAt": "2026-11-01T10:00:00.000Z",
        "user": None,
    }
    assert comment_record(comment, "ENG-7", {}, TEAM, "org-1", _nobody) is None
