# Slack connector

Reads a Slack workspace's channels as Honcho ingest records, each thread's
replies in its channel, and writes them to JSONL files or hands them to the
Honcho CLI to import. It has no install flow yet: it runs with your own Slack
app's bot token.

> **Experimental.** Ingest into auto workspaces is experimental, and so is
> this connector: its records, its options and the ingest API it sends to may
> change or stop working without notice. The CLI commands that import and review
> its output run only with `HONCHO_EXPERIMENTAL=1` set.

## What it needs

A Slack app installed in the workspace, and its bot token (`xoxb-...`) in a
file, with these bot scopes:

- `channels:read` and `channels:history`, for public channels;
- `groups:read` and `groups:history`, for private channels;
- `users:read` and `users:read.email`, for names and for the email that links a
  Slack account to the same person's accounts on other sources. Without
  `users:read.email` accounts are still named, but not linked by email;
- `files:read`, for the text of attached files. Without it messages are still
  read, with their files' names only. An app that had its scopes before this one
  was needed has to be reinstalled in the workspace after adding it.

The app reads only channels it has been added to (`/invite @app` in the
channel). Direct messages and group DMs are never read.

To follow the workspace live (`--follow`), the app also needs:

- **Socket Mode** turned on (Settings → Socket Mode), and an app-level token
  (`xapp-...`, Basic Information → App-Level Tokens) with `connections:write`,
  in a second file. Socket Mode is a connection the follower opens itself, so
  nothing has to reach the machine it runs on.
- **Event Subscriptions** on, with these bot events: `message.channels` (and
  `message.groups` for private channels), `member_joined_channel`,
  `channel_left` and `channel_rename` (and `group_left` and `group_rename` for
  private channels).

## Use

```bash
# The channels an export would read, and the public ones the app isn't in
honcho-slack channels --token-file ~/.slack.token

# Export to files (refuses a directory inside a git checkout)
honcho-slack export --token-file ~/.slack.token \
    [--channel ID ... | --channels-file FILE] --out ~/slack-export

# Or, installed next to the Honcho CLI, read and import in one step
# with the CLI's own workspace and key
export HONCHO_EXPERIMENTAL=1
honcho ingest from slack --token-file ~/.slack.token -w acme
```

The package registers itself as the `slack` source for `honcho ingest from`
(`pip install honcho-cli ./connectors/common ./connectors/slack`). There the CLI sends the records
and holds back bot records no person interacted with (`--bots`).

**Following live.** `honcho ingest from slack --follow --token-file
~/.slack.token --app-token-file ~/.slack-app.token -w acme` catches up from the
position saved in Honcho, then takes new messages, replies, edits and deletes
over Socket Mode until stopped (Ctrl-C). Run it again, on any machine, and it
carries on from where it got to. A public channel the app is added to is
followed from its start (with the default selection), and one it leaves isn't
followed any more, including while it was disconnected: each reconnect lists
the channels again.

After any downtime, new messages come back from history, and so do new replies
in threads started up to 7 days before where it got to. A reply in an older
thread posted while it was down isn't seen, nor a message created and deleted
while it was down. Edits and deletes are taken while connected, and change
stored records only during the dry run. A deleted message's files are deleted
with it only when the same run sent them: Slack names just the message.

**Which channels.** By default, every public channel the app is in, archived
ones included. `--channel` (repeatable) or `--channels-file` (one ID per line,
`#` starts a comment) names channels instead. A private channel is read only
when it's named: who can see a channel isn't who can query the workspace, so
each private channel is added on purpose.

## What a record holds

| Ingest field | From Slack |
| --- | --- |
| `source` | `slack` |
| `source_instance` | the workspace's team ID |
| `source_id` | `CHANNEL:ts`: a message's `ts` is unique only within its channel |
| `created_at` / `revised_at` | the message's `ts`, and its last edit |
| `container` | the channel: `id` and `name` |
| `author` | the account, with its display name, its username as `handle`, its other names as `aliases`, its profile email, and `bot` for bots, apps and Slackbot. An integration posting without an account of its own is named for the integration |
| `participants` | the accounts its text mentions, by ID, and, for a thread reply, whoever started the thread |
| `content` | the text as written with mentions as names: `@Maya Ortiz`, `#random` for a public or selected channel, `@eng` for a user group Slack labels (one nothing names stays as sent); a link as its address, or `label (address)` when its label isn't the address; Slack's `&amp;`, `&lt;` and `&gt;` as the characters they stand for; when empty, its blocks' text; then attachments' text and a `[file: name]` line per file |
| `metadata` | `url`, the link to the message; `slack_channel_id` and `slack_ts`; `reply_to` and `thread` (the parent's `source_id`) for a thread reply (the parent itself has neither); `broadcast` for a reply also sent to the channel; `slack_subtype`, `files`, `truncated` |

**Attached text files.** Markdown and plain text files up to 1 MB are downloaded
and sent as records of their own, right after their message: see
[Shared connector code](../common/README.md#a-files-record) for what each holds.
Other files, larger ones and any that can't be downloaded keep only their name
in the message, and the log says why. Files shared from
outside Slack (a Google Drive link, say) are never downloaded.

A thread's replies stay in their channel's session, merged in by time, so a
channel's records arrive oldest first. A reply also sent to the channel is one
record. Join, leave, topic and pin notices, and the placeholder left by a
deleted thread parent, aren't records.

Names, in mentions too, are as of the read. A message read again after someone
it mentions was renamed has different text, so ingest refuses it
(`content_conflict`) and keeps the stored one.

The same goes for messages imported before links were written as addresses and
Slack's escapes undone: read again, one with a link or an `&`, `<` or `>` comes
back as `content_conflict` and keeps its stored form. To store them as they read
now, delete the imported sessions (`honcho ingest reset`) and import again.
