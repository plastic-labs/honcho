"""Slack messages as ingest records."""

from typing import Any

from honcho_slack.mapping import (
    MAX_CONTENT,
    Container,
    delete_record,
    permalink,
    person,
    shared_files,
    to_record,
    ts_time,
)

from .fakes import CI, JESS, MAYA, TEAM, message

DEV = Container(id="C1DEV", name="dev")
USERS = {u["id"]: u for u in (JESS, MAYA, CI)}


def test_a_message_keeps_its_text_time_channel_and_author() -> None:
    record = to_record(
        message("1700000000.000100", "U1JESS", "Morning"), DEV, TEAM, USERS
    )

    assert record is not None
    assert record["source"] == "slack"
    assert record["source_instance"] == TEAM
    assert record["source_id"] == "C1DEV:1700000000.000100"
    assert record["created_at"] == "2023-11-14T22:13:20.000100+00:00"
    assert record["revised_at"] is None
    assert record["container"] == {"id": "C1DEV", "name": "dev"}
    assert record["content"] == "Morning"
    # Without the workspace's address there's no link, but its parts are kept.
    assert record["metadata"] == {
        "slack_channel_id": "C1DEV",
        "slack_ts": "1700000000.000100",
    }


def test_a_message_links_back_to_itself_and_a_reply_to_its_thread() -> None:
    url = "https://acme.slack.com/"
    posted = message("1700000000.000100", "U1JESS", "Morning")
    record = to_record(posted, DEV, TEAM, USERS, workspace_url=url)

    assert record is not None
    link = "https://acme.slack.com/archives/C1DEV/p1700000000000100"
    assert record["metadata"]["url"] == link
    # A thread's parent names its own thread; only a reply's link needs to.
    assert permalink(url, "C1DEV", "1700000000.000100", "1700000000.000100") == link
    assert permalink(url, "C1DEV", "1700000000.000100", "1690000000.000200") == (
        f"{link}?thread_ts=1690000000.000200&cid=C1DEV"
    )


def test_an_author_carries_their_email_handle_and_other_names() -> None:
    assert person(JESS) == {
        "id": "U1JESS",
        "name": "jess",
        "handle": "jess",
        "aliases": ["Jess Park"],
        "email": "jess@team.example",
    }
    # No display name: the real name is the name.
    assert person(MAYA)["name"] == "Maya Ortiz"
    assert person(CI)["bot"] is True


def test_people_mentioned_are_participants_and_named_in_the_text() -> None:
    text = "Thanks <@U2MAYA>, and <@U9CI|ci-bot> again <@U2MAYA>"
    record = to_record(message("1.000001", "U1JESS", text), DEV, TEAM, USERS)

    assert record is not None
    assert record["content"] == "Thanks @Maya Ortiz, and @CI again @Maya Ortiz"
    assert [p["id"] for p in record["participants"]] == ["U2MAYA", "U9CI"]
    assert record["participants"][1]["bot"] is True


def test_channels_groups_and_unknown_people_are_named_when_something_names_them() -> (
    None
):
    text = (
        "<#C2RANDOM> <#C2RANDOM|> <#C8OLD|old> <#G9SECRET> "
        "<!subteam^S1|@eng> <!subteam^S2> <@U8ELSE> <@U8ELSE|sam> <!here>"
    )
    record = to_record(
        message("1.000001", "U1JESS", text),
        DEV,
        TEAM,
        USERS,
        channels={"C2RANDOM": "random"},
    )

    assert record is not None
    assert record["content"] == (
        "#random #random #old <#G9SECRET> @eng <!subteam^S2> @user-U8ELSE @sam <!here>"
    )
    assert [p["id"] for p in record["participants"]] == ["U8ELSE"]


def test_a_messages_files_are_listed_without_deleted_ones() -> None:
    link = "https://files.slack.com/files-pri/T0-F1/plan.md"
    posted = message(
        "1.000001",
        "U1JESS",
        "",
        files=[
            {"id": "F1", "name": "plan.md", "url_private": link, "size": 5},
            {"id": "F2", "mode": "tombstone"},
        ],
    )
    [file] = shared_files(posted, "C1DEV")

    assert file.source_id == "C1DEV:1.000001:file:F1"
    assert (file.name, file.url, file.size) == ("plan.md", link, 5)


def test_a_reply_stays_in_its_channel_linked_to_the_thread_parent() -> None:
    reply = message(
        "2.000001", "U2MAYA", "On it", thread_ts="1.000001", parent_user_id="U1JESS"
    )
    record = to_record(reply, DEV, TEAM, USERS)

    assert record is not None
    assert record["container"]["id"] == "C1DEV"
    assert record["metadata"]["reply_to"] == "C1DEV:1.000001"
    assert record["metadata"]["thread"] == "C1DEV:1.000001"
    # Whoever started the thread is who the reply answers.
    assert [p["id"] for p in record["participants"]] == ["U1JESS"]


def test_a_thread_parent_stays_in_the_channels_conversation() -> None:
    parent = message(
        "1.000001", "U1JESS", "Ship it?", thread_ts="1.000001", reply_count=3
    )
    record = to_record(parent, DEV, TEAM, USERS)

    assert record is not None
    assert "reply_to" not in record["metadata"]
    assert "thread" not in record["metadata"]


def test_an_integrations_message_is_by_a_bot_named_for_it() -> None:
    posted = message(
        "1.000001", None, "Deployed v2", subtype="bot_message", bot_id="B1"
    )
    record = to_record(
        posted, DEV, TEAM, USERS, {"B1": {"id": "B1", "name": "deploys"}}
    )

    assert record is not None
    assert record["author"] == {"id": "B1", "name": "deploys", "bot": True}
    # An app posting as its own user is a bot too.
    by_app = message("2.000001", "U9CI", "Reminder", bot_id="B2")
    record = to_record(by_app, DEV, TEAM, USERS)
    assert record is not None and record["author"]["bot"] is True


def test_a_person_posting_through_an_app_is_still_a_person() -> None:
    through_app = message("2.000001", "U2MAYA", "Reminder", bot_id="B2")
    record = to_record(through_app, DEV, TEAM, USERS)
    assert record is not None and "bot" not in record["author"]


def test_an_edited_message_says_when_it_changed() -> None:
    edited = message("1.000001", "U1JESS", "Lunch at 1?", edited={"ts": "60.000000"})
    record = to_record(edited, DEV, TEAM, USERS)

    assert record is not None
    assert record["revised_at"] == ts_time("60.000000").isoformat()


def test_notices_and_empty_messages_are_not_records() -> None:
    for subtype in ("channel_join", "channel_topic", "pinned_item", "tombstone"):
        notice = message("1.000001", "U1JESS", "something", subtype=subtype)
        assert to_record(notice, DEV, TEAM, USERS) is None
    assert to_record(message("1.000001", "U1JESS", "  "), DEV, TEAM, USERS) is None


def test_attachments_blocks_and_files_become_text() -> None:
    rich = message(
        "1.000001",
        None,
        "",
        subtype="bot_message",
        bot_id="B1",
        blocks=[
            {"type": "section", "text": {"type": "mrkdwn", "text": "Build *failed*"}}
        ],
        attachments=[{"title": "main #42", "text": "2 tests failed"}],
        files=[{"name": "log.txt"}],
    )
    record = to_record(rich, DEV, TEAM, USERS)

    assert record is not None
    assert (
        record["content"] == "Build *failed*\nmain #42\n2 tests failed\n[file: log.txt]"
    )
    assert record["metadata"]["files"] == ["log.txt"]


def test_an_unknown_account_is_named_by_its_id() -> None:
    record = to_record(message("1.000001", "U7OTHER", "hi <@U8ELSE>"), DEV, TEAM, USERS)

    assert record is not None
    assert record["author"] == {"id": "U7OTHER", "name": "U7OTHER"}
    assert record["participants"] == [{"id": "U8ELSE", "name": "U8ELSE"}]


def test_long_text_is_cut_to_the_ingest_limit() -> None:
    record = to_record(
        message("1.000001", "U1JESS", "x" * (MAX_CONTENT + 5)), DEV, TEAM, USERS
    )

    assert record is not None
    assert len(record["content"]) == MAX_CONTENT
    assert record["metadata"]["truncated"] is True


def test_a_deleted_message_is_a_delete_record_with_the_same_id() -> None:
    assert delete_record(TEAM, "C1DEV:1.000001") == {
        "op": "delete",
        "source": "slack",
        "source_instance": TEAM,
        "source_id": "C1DEV:1.000001",
    }


def test_a_message_written_only_in_rich_text_blocks_keeps_its_text_and_mentions() -> (
    None
):
    blocks = [
        {
            "type": "rich_text",
            "elements": [
                {
                    "type": "rich_text_section",
                    "elements": [
                        {"type": "text", "text": "Review please "},
                        {"type": "user", "user_id": "U2MAYA"},
                        {"type": "emoji", "name": "eyes"},
                    ],
                },
                {
                    "type": "rich_text_list",
                    "elements": [
                        {
                            "type": "rich_text_section",
                            "elements": [{"type": "text", "text": "parser"}],
                        },
                        {
                            "type": "rich_text_section",
                            "elements": [
                                {"type": "link", "url": "https://example.com/pr/1"}
                            ],
                        },
                    ],
                },
            ],
        }
    ]
    record = to_record(
        message("1.000001", "U1JESS", "", blocks=blocks), DEV, TEAM, USERS
    )

    assert record is not None
    assert record["content"] == (
        "Review please @Maya Ortiz:eyes:\n- parser\n- https://example.com/pr/1"
    )
    assert [p["id"] for p in record["participants"]] == ["U2MAYA"]


def test_a_mention_in_an_attachment_is_a_participant() -> None:
    posted = message(
        "1.000001",
        None,
        "",
        subtype="bot_message",
        bot_id="B1",
        attachments=[{"text": "Assigned to <@U1JESS>"}],
    )
    record = to_record(posted, DEV, TEAM, USERS)

    assert record is not None
    assert [p["id"] for p in record["participants"]] == ["U1JESS"]


def test_an_attachment_with_only_blocks_keeps_their_text() -> None:
    posted = message(
        "1.000001",
        None,
        "",
        subtype="bot_message",
        bot_id="B1",
        attachments=[
            {
                "blocks": [
                    {
                        "type": "section",
                        "text": {"type": "mrkdwn", "text": "Review <@U1JESS>"},
                    }
                ]
            }
        ],
    )
    record = to_record(posted, DEV, TEAM, USERS)

    assert record is not None
    assert record["content"] == "Review @jess"
    assert [p["id"] for p in record["participants"]] == ["U1JESS"]


def test_a_link_preview_is_not_the_authors_words() -> None:
    linked = message(
        "1.000001",
        "U1JESS",
        "<https://github.com/plastic-labs/honcho|linky>",
        attachments=[
            {
                "from_url": "https://github.com/plastic-labs/honcho",
                "original_url": "https://github.com/plastic-labs/honcho",
                "service_name": "GitHub",
                "title": "GitHub - plastic-labs/honcho",
                "text": "Memory library for building stateful agents",
            },
            {"title": "Build #42", "text": "passed"},
        ],
    )
    record = to_record(linked, DEV, TEAM, USERS)

    assert record is not None
    assert record["content"] == (
        "linky (https://github.com/plastic-labs/honcho)\nBuild #42\npassed"
    )


def test_a_shared_message_is_kept_though_it_has_a_permalink() -> None:
    shared = message(
        "1.000001",
        "U1JESS",
        "",
        attachments=[
            {
                "is_share": True,
                "is_msg_unfurl": True,
                "from_url": "https://dev.slack.com/archives/C1/p1",
                "text": "the shared words",
            }
        ],
    )
    record = to_record(shared, DEV, TEAM, USERS)

    assert record is not None
    assert record["content"] == "the shared words"


def test_an_ordered_list_continues_its_numbers_after_a_sub_list() -> None:
    def item(text: str) -> dict[str, Any]:
        return {
            "type": "rich_text_section",
            "elements": [{"type": "text", "text": text}],
        }

    blocks = [
        {
            "type": "rich_text",
            "elements": [
                {"type": "rich_text_list", "style": "ordered", "elements": [item("a")]},
                {
                    "type": "rich_text_list",
                    "style": "bullet",
                    "elements": [item("sub")],
                },
                {
                    "type": "rich_text_list",
                    "style": "ordered",
                    "offset": 1,
                    "elements": [item("b")],
                },
            ],
        }
    ]
    record = to_record(
        message("1.000001", "U1JESS", "", blocks=blocks), DEV, TEAM, USERS
    )

    assert record is not None
    assert record["content"] == "1. a\n- sub\n2. b"


def test_an_ordered_list_in_blocks_keeps_its_numbers() -> None:
    blocks = [
        {
            "type": "rich_text",
            "elements": [
                {
                    "type": "rich_text_list",
                    "style": "ordered",
                    "elements": [
                        {
                            "type": "rich_text_section",
                            "elements": [{"type": "text", "text": "first"}],
                        },
                        {
                            "type": "rich_text_section",
                            "elements": [{"type": "text", "text": "second"}],
                        },
                    ],
                }
            ],
        }
    ]
    record = to_record(
        message("1.000001", "U1JESS", "", blocks=blocks), DEV, TEAM, USERS
    )

    assert record is not None
    assert record["content"] == "1. first\n2. second"


def _content(text: str) -> str:
    record = to_record(message("1.000001", "U1JESS", text), DEV, TEAM, USERS)
    assert record is not None
    return record["content"]


def test_a_link_is_written_as_its_address() -> None:
    assert _content("see <https://example.com/a?x=1&amp;y=2>") == (
        "see https://example.com/a?x=1&y=2"
    )
    # A label that is the address, or the start of it, adds nothing.
    assert _content(
        "<https://x.com/someone/status/1?s=20|x.com/someone/status/1?s=20>"
    ) == ("https://x.com/someone/status/1?s=20")
    assert _content("<https://openrouter.ai/blog/zdr/|openrouter.ai/blog/zdr>") == (
        "https://openrouter.ai/blog/zdr/"
    )
    assert _content("<https://example.com/very/long/path|example.com/very/lo…>") == (
        "https://example.com/very/long/path"
    )
    assert _content("<mailto:sam@example.com|sam@example.com>") == "sam@example.com"


def test_a_link_with_its_own_label_keeps_both() -> None:
    assert _content("read <https://docs.example.com/guide|the guide> first") == (
        "read the guide (https://docs.example.com/guide) first"
    )


def test_slacks_escapes_are_undone_after_its_markup_is_read() -> None:
    assert _content("Tom &amp; Jerry &lt;3 a &gt; b") == "Tom & Jerry <3 a > b"
    assert _content("written as &amp;lt; in html") == "written as &lt; in html"
    # Escaped text is text, never markup: this was typed, not a mention.
    assert _content("type &lt;@U2MAYA&gt; to mention <@U2MAYA>") == (
        "type <@U2MAYA> to mention @Maya Ortiz"
    )


def test_a_link_beside_a_mention_stays_apart_from_it() -> None:
    assert _content("<@U9CI><https://example.com>") == "@CI https://example.com"


def test_an_email_link_with_its_own_label_keeps_the_address() -> None:
    assert _content("<mailto:help@example.com|the help desk>") == (
        "the help desk (help@example.com)"
    )


def test_text_slack_doesnt_escape_is_kept_as_written() -> None:
    shared = message(
        "1.000001",
        "U1JESS",
        "notes",
        files=[{"id": "F1", "name": "Q&amp;A <draft>.txt", "mode": "hosted"}],
    )
    record = to_record(shared, DEV, TEAM, USERS)
    assert record is not None
    assert record["content"] == "notes\n[file: Q&amp;A <draft>.txt]"

    blocks = [
        {
            "type": "rich_text",
            "elements": [
                {
                    "type": "rich_text_section",
                    "elements": [
                        {"type": "text", "text": "Tom &amp; Jerry, typed <@U2MAYA> "},
                        {"type": "user", "user_id": "U2MAYA"},
                    ],
                }
            ],
        }
    ]
    record = to_record(
        message("1.000002", "U1JESS", "", blocks=blocks), DEV, TEAM, USERS
    )
    assert record is not None
    assert record["content"] == "Tom &amp; Jerry, typed <@U2MAYA> @Maya Ortiz"
    assert [p["id"] for p in record["participants"]] == ["U2MAYA"]


def test_a_mention_after_a_link_stays_apart_from_it() -> None:
    assert _content("<https://example.com><@U9CI>") == "https://example.com @CI"


def test_a_name_from_a_profile_is_written_as_it_is() -> None:
    odd = {"id": "U7ODD", "name": "odd", "profile": {"real_name": "CI &amp; CD <ops>"}}
    record = to_record(
        message("1.000001", "U1JESS", "thanks <@U7ODD> in <#C5OPS>"),
        DEV,
        TEAM,
        {**USERS, "U7ODD": odd},
        channels={"C5OPS": "ops&amp;dev"},
    )
    assert record is not None
    assert record["content"] == "thanks @CI &amp; CD <ops> in #ops&amp;dev"
    assert record["participants"][0]["name"] == "CI &amp; CD <ops>"


def test_a_rich_text_link_is_written_whatever_its_scheme() -> None:
    blocks = [
        {
            "type": "rich_text",
            "elements": [
                {
                    "type": "rich_text_section",
                    "elements": [
                        {
                            "type": "link",
                            "url": "slack://channel?id=C1",
                            "text": "Open",
                        },
                        {"type": "text", "text": " and "},
                        {"type": "link", "url": "https://example.com/a"},
                    ],
                }
            ],
        }
    ]
    record = to_record(
        message("1.000002", "U1JESS", "", blocks=blocks), DEV, TEAM, USERS
    )
    assert record is not None
    assert record["content"] == "Open (slack://channel?id=C1) and https://example.com/a"


def test_a_whole_label_that_starts_the_address_is_kept() -> None:
    assert _content("<https://github.com/acme|git>") == "git (https://github.com/acme)"
    assert _content("see <https://docs.example.com/guide|docs>") == (
        "see docs (https://docs.example.com/guide)"
    )
    # The address itself as the label, in any case, adds nothing.
    assert _content("<https://example.com|Example.com>") == "https://example.com"


def test_a_link_of_any_scheme_in_the_text_is_written_out() -> None:
    assert _content("call <tel:+15551234567|555-123-4567>") == (
        "call 555-123-4567 (tel:+15551234567)"
    )
    assert _content("<slack://channel?id=C1|Open>") == "Open (slack://channel?id=C1)"
